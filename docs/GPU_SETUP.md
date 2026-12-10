# GPU Setup

## Environment

Use Linux with a CUDA-enabled PyTorch build compatible with the server driver. The repository's `requirements-pipeline.txt` pins CPU/data packages; install the appropriate PyTorch wheel for the server separately, then install model tooling from the Minitaur baseline requirements. Record `python -m pip freeze` with each run. Do not assume a particular VRAM figure is sufficient without testing the exact sequence lengths and attention implementation.

```bash
git clone https://github.com/Leonardo-DongCaprio/CentaurLLM.git
cd CentaurLLM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)'
export HF_HOME=/scratch/$USER/hf_cache
python -m pip install -r requirements-pipeline.txt
python -m pip install -r artifacts/minitaur_baseline/requirements.txt
python -m pip freeze > environment-lock.txt
```

Install a CUDA-matched PyTorch version from the official PyTorch selector before the requirements above if it is not present. Authenticate through `hf auth login` only when the account has legitimate access to the gated repository; never put tokens in scripts or logs. Download the exact revision using `huggingface-cli download marcelbinz/Llama-3.1-Minitaur-8B --revision 7e784a8933931f4e8a6954aa0d8dae5f5b0b764d` after access is confirmed.

For driver 495.44, choose a PyTorch CUDA 11.x build such as the official cu118 wheel rather than a CUDA 12.x build: NVIDIA's compatibility table places CUDA 11.x minor-version compatibility below driver 525, while CUDA 12.x requires driver 525 or newer. CUDA 11.x minor-version compatibility has limits, so verify the installed PyTorch runtime and run the smoke commands below before any dataset job. See [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) and [PyTorch previous-version install commands](https://pytorch.org/get-started/previous-versions/).

## Sanity commands

```bash
python artifacts/minitaur_baseline/validate_minitaur_tokenizer.py --help
python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py --contexts artifacts/minitaur_baseline/smoke_test_contexts.csv --output outputs/smoke.csv --limit 4 --local-files-only
python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py --contexts artifacts/minitaur_baseline/pilot_contexts_v2.csv --output outputs/pilot16.csv --limit 16 --split 'SAE Training'
python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py --contexts artifacts/minitaur_baseline/pilot_contexts_v2.csv --output outputs/pilot400.csv --split 'SAE Training'
```

These commands require local context CSVs and the pinned model cache. The examples do not download the model or run automatically during setup. For sharding use the same `--num-shards N` and distinct `--shard-index` values, then `scripts/merge_shards.py` with matching run manifests.

## Two-GPU smoke and integration checks

Use fresh private paths. `LONG_CONTEXTS` must point to one row from the unprotected **SAE Training** split whose recorded token length is 31,887 (or an equivalent-length non-protected fixture); never select a Final Steering Evaluation row. The small SAE below is only a plumbing check with one epoch. Feature IDs are read from the newly created checkpoint, so no existing feature ID or checkpoint is assumed.

```bash
export PRIVATE=/data/centaur
export SAE_CONTEXTS="$PRIVATE/context_sae_training_filtered.csv"
export CONTEXTS="$PRIVATE/context_filtered.csv"
export LONG_CONTEXTS="$PRIVATE/smoke_inputs/nonprotected_31887_token_context.csv"
SMOKE="$(mktemp -d "$PRIVATE/minitaur-two-gpu-smoke.XXXXXX")"

# Two-GPU load only; the report includes peak allocated/reserved memory per visible GPU.
CUDA_VISIBLE_DEVICES=0,1 python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --load-only --load-report "$SMOKE/model-loading.json" --local-files-only \
  --model-sharding two-gpu --device cuda --dtype bfloat16

# Short baseline and the long-context memory check. Baseline run metadata records per-GPU peaks.
CUDA_VISIBLE_DEVICES=0,1 python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts "$SAE_CONTEXTS" --output "$SMOKE/baseline-short.csv" \
  --split 'SAE Training' --variants full_prefix --limit 2 --local-files-only \
  --model-sharding two-gpu --prefill-mode chunked --prefill-chunk-size 512 --dtype bfloat16
CUDA_VISIBLE_DEVICES=0,1 python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts "$LONG_CONTEXTS" --output "$SMOKE/baseline-long.csv" \
  --split 'SAE Training' --variants full_prefix --limit 1 --local-files-only \
  --model-sharding two-gpu --prefill-mode chunked --prefill-chunk-size 512 --dtype bfloat16
python - "$SMOKE/baseline-long.csv" <<'PY'
import csv,sys
with open(sys.argv[1],newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
assert len(rows)==1 and abs(int(rows[0]['prompt_token_length'])-31887)<=16, rows
print('long prompt tokens:',rows[0]['prompt_token_length'])
PY

# Compare full and chunked activation tensors from the same two SAE Training rows.
for mode in full chunked; do
  CUDA_VISIBLE_DEVICES=0,1 python scripts/extract_activations.py \
    --contexts "$SAE_CONTEXTS" --layers 12 --prompt-variant full_prefix \
    --split 'SAE Training' --token-position opening_delimiter --limit 2 --chunk-size 2 \
    --device cuda --dtype bfloat16 --model-sharding two-gpu --prefill-mode "$mode" \
    --prefill-chunk-size 512 --local-files-only --output-dir "$SMOKE/activations-$mode"
done
python - "$SMOKE" <<'PY'
from pathlib import Path
import sys,torch
root=Path(sys.argv[1])
a=torch.load(root/'activations-full/layer_12_shard_0_chunk_00000.pt',map_location='cpu',weights_only=True)
b=torch.load(root/'activations-chunked/layer_12_shard_0_chunk_00000.pt',map_location='cpu',weights_only=True)
torch.testing.assert_close(a,b,atol=5e-2,rtol=1e-2)
print('activation max abs difference:',float((a.float()-b.float()).abs().max()))
PY

# Train a tiny plumbing-check SAE using the existing leakage-safe split procedure.
CUDA_VISIBLE_DEVICES=0,1 python scripts/extract_activations.py \
  --contexts "$SAE_CONTEXTS" --layers 12 --prompt-variant game_local \
  --split 'SAE Training' --token-position opening_delimiter --limit 128 --chunk-size 32 \
  --device cuda --dtype bfloat16 --model-sharding two-gpu --prefill-mode chunked \
  --prefill-chunk-size 512 --local-files-only --output-dir "$SMOKE/sae-activations"
python scripts/assemble_activations.py --input-dir "$SMOKE/sae-activations" --layer 12 \
  --split 'SAE Training' --output "$SMOKE/sae-train-activations.pt"
python scripts/split_sae_train_validation.py \
  --activations "$SMOKE/sae-train-activations.pt" \
  --metadata "$SMOKE/sae-train-activations_metadata.csv" --contexts "$SAE_CONTEXTS" \
  --output-dir "$SMOKE/sae-split" --validation-fraction 0.1 --seed 42
CUDA_VISIBLE_DEVICES=0 python scripts/train_sae.py \
  --train "$SMOKE/sae-split/train_activations.pt" \
  --validation "$SMOKE/sae-split/internal_validation_activations.pt" \
  --output-dir "$SMOKE/sae-checkpoint" --dictionary-size 128 --top-k 8 \
  --epochs 1 --batch-size 16 --lr 3e-4 --seed 42 --device cuda \
  --layer 12 --token-position opening_delimiter --prompt-variant game_local

# Run matching Feature Validation baseline, derive a fired feature from the new checkpoint,
# then check zero and non-zero steering. These commands never use Final Steering Evaluation.
CUDA_VISIBLE_DEVICES=0,1 python artifacts/minitaur_baseline/evaluate_minitaur_baseline.py \
  --contexts "$CONTEXTS" --output "$SMOKE/feature-validation-baseline.csv" \
  --split 'Feature Validation' --variants game_local --limit 16 --local-files-only \
  --model-sharding two-gpu --prefill-mode chunked --prefill-chunk-size 512 --dtype bfloat16
CHECKPOINT="$SMOKE/sae-checkpoint/sae_checkpoint.pt"
FEATURE_ID="$(python - "$CHECKPOINT" <<'PY'
import sys,torch
c=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
values=c.get('feature_stats',{}).get('max')
if values is None:raise SystemExit('Checkpoint has no feature max statistics')
ids=[i for i,v in enumerate(values.tolist()) if v>0]
if not ids:raise SystemExit('Smoke SAE has no fired feature to steer')
print(ids[0])
PY
)"
for strength in 0 0.05; do
  CUDA_VISIBLE_DEVICES=0,1 python scripts/evaluate_steering.py \
    --contexts "$CONTEXTS" --baseline "$SMOKE/feature-validation-baseline.csv" \
    --checkpoint "$CHECKPOINT" --layer 12 --features "$FEATURE_ID" \
    --mode add --strength "$strength" --strength-reference max \
    --prompt-variant game_local --split 'Feature Validation' \
    --token-position opening_delimiter --limit 4 --local-files-only \
    --device cuda --dtype bfloat16 --model-sharding two-gpu \
    --prefill-mode chunked --prefill-chunk-size 512 \
    --output "$SMOKE/steering-$strength.csv" > "$SMOKE/steering-$strength-gpu.json"
done
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
echo "Smoke artifacts: $SMOKE"
```

The Baseline output manifest must match the steering model and prefill settings, and each steering output reports `gpu_memory_peaks_by_device`; baseline run metadata and the load report record the same per-GPU peak allocated/reserved values. The long-context CSV is required to stay in SAE Training and should be a newly created smoke input, not an original result file.

## Memory estimates

The tested local CPU environment's exact versions are recorded in `requirements-test-macos-py311.lock`. That lock is platform-specific and is not a CUDA lock. The following are planning estimates, not measured requirements. Full BF16 weights for an 8B model alone are on the order of 16 GB decimal before KV cache, CUDA context, temporary tensors, and allocator overhead. 24 GB may be too constrained for long contexts; 40/48 GB is more practical for baseline and selected-layer activation extraction; 80 GB gives more headroom for large batches and SAE training. Keep batch size 1 for initial inference, monitor peak memory, and never silently truncate prompts. SAE training memory depends on activation rows, hidden width, dictionary expansion, optimizer state, and batch size; use chunked activation storage and start with a small validated batch.

For a long baseline prompt, the evaluator supports `--prefill-mode chunked --prefill-chunk-size 512`. This keeps the full prompt and full KV cache but lowers transient prefill activation size; it does not reduce the model weights or final KV-cache requirement. The existing scoring probabilities are unchanged, and `full` remains the default. The selected mode and effective chunk size enter the run manifest/config fingerprint. Start with a fresh result output path and a small, representative GPU check; synthetic equivalence tests do not establish GPU memory fit.
