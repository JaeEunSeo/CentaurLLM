#!/usr/bin/env python3
"""Extract prompt-only residual activations from a local frozen causal LM."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "artifacts" / "minitaur_baseline"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BASELINE))
from centaur_pipeline.activation import extract_dataset
from centaur_pipeline.provenance import file_sha256
from evaluate_minitaur_baseline import _load_model
from model_sharding import model_input_device

VARIANT_COLUMNS = {"full_prefix": "full_prefix_prompt", "game_local": "game_local_prompt",
                   "game_local_with_instructions": "game_local_with_instructions_prompt"}


def add_local_model_loading_options(parser):
    local_group = parser.add_mutually_exclusive_group()
    local_group.add_argument("--local-files-only", dest="local_files_only", action="store_true",
                             help="Load only model files already present in the local cache (default)")
    local_group.add_argument("--allow-network-model-download", dest="local_files_only", action="store_false",
                             help="Explicitly allow fetching model files from the network")
    parser.set_defaults(local_files_only=True)
    return parser


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts", required=True, type=Path)
    p.add_argument("--model-id", default="marcelbinz/Llama-3.1-Minitaur-8B")
    p.add_argument("--revision", default="7e784a8933931f4e8a6954aa0d8dae5f5b0b764d")
    p.add_argument("--layers", required=True, help="Comma-separated 0-based layer IDs; negative indexes allowed")
    p.add_argument("--prompt-variant", choices=VARIANT_COLUMNS, required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--token-position", choices=["prompt_last", "opening_delimiter"], default="opening_delimiter")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--model-sharding", choices=["single", "two-gpu"], default="single")
    p.add_argument("--prefill-mode", choices=["full", "chunked"], default="full")
    p.add_argument("--prefill-chunk-size", type=int, default=512)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--chunk-size", type=int, default=128, help="Rows per output tensor chunk")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="Optional row cap for smoke/integration runs")
    add_local_model_loading_options(p)
    a = p.parse_args()
    if a.num_shards < 1 or not 0 <= a.shard_index < a.num_shards:
        raise SystemExit("Invalid shard coordinates")
    if a.prefill_chunk_size < 1 or a.chunk_size < 1:
        raise SystemExit("Chunk sizes must be positive")
    if a.model_sharding == "two-gpu" and a.device != "cuda":
        raise ValueError("Two-GPU mode requires --device cuda")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no model download attempted")
    if a.device == "cuda" and a.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA device does not report BF16 support; explicitly choose --dtype float16")
    if not a.contexts.is_file():
        raise FileNotFoundError(a.contexts)
    with a.contexts.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("Input CSV is empty; refusing to create activation outputs")
    if a.limit < 0:
        raise SystemExit("--limit must be non-negative")
    rows = [r for r in rows if r.get("split") == a.split and
        int.from_bytes(hashlib.sha256(r["unique_prompt_id"].encode()).digest()[:8], "big") % a.num_shards == a.shard_index]
    if a.limit:
        rows = rows[:a.limit]
    if not rows:
        raise SystemExit("No contexts in this shard")

    dtype = torch.bfloat16 if a.dtype == "bfloat16" else torch.float16
    active_gpu_indices = list(range(torch.cuda.device_count())) if a.device.startswith("cuda") else []
    if active_gpu_indices:
        from model_sharding import reset_gpu_memory_stats
        reset_gpu_memory_stats(active_gpu_indices)
    model, tokenizer = _load_model(a.model_id, a.revision, a.device, dtype, a.local_files_only,
                                   "sdpa", model_sharding=a.model_sharding)
    input_device = model_input_device(model)
    device_map = getattr(model, "hf_device_map", None)
    if device_map is not None:
        device_map = {key: str(value) for key, value in device_map.items()}
    for param in model.parameters():
        param.requires_grad_(False)
    layers = [int(x) for x in a.layers.split(",") if x.strip()]
    n, report = extract_dataset(model, tokenizer, rows, layers, VARIANT_COLUMNS[a.prompt_variant],
        a.prompt_variant, a.split, a.token_position, a.output_dir, str(a.shard_index), a.chunk_size,
        a.model_id, a.revision, a.dtype, a.seed, a.model_sharding, a.prefill_mode,
        a.prefill_chunk_size, device_map, file_sha256(a.contexts), input_device)
    from model_sharding import gpu_memory_report
    print(json.dumps({"selected_rows": n, "input_device": str(input_device), "model_device_map": device_map,
                      "gpu_memory_peaks_by_device": gpu_memory_report(active_gpu_indices), **report}, indent=2))


if __name__ == "__main__":
    main()
