"""Layer-aligned residual-stream extraction for prompt-only choice contexts.

Layer ``i`` is the post-block residual stream. Chunked prefill retains the
complete KV cache and absolute positions; no prompt tokens are truncated.
"""
from __future__ import annotations
import csv, json, hashlib, os
from pathlib import Path
import torch
from .provenance import fingerprint, write_or_validate_manifest


def resolve_layers(model, layers):
    backbone = getattr(model, "model", None)
    blocks = getattr(backbone, "layers", None)
    if blocks is None:
        raise TypeError("Expected a Llama-like model.model.layers decoder stack")
    n = len(blocks)
    resolved = [i if i >= 0 else n + i for i in layers]
    if any(i < 0 or i >= n for i in resolved):
        raise IndexError(f"Layer indices must address 0..{n-1}")
    if len(set(resolved)) != len(resolved):
        raise ValueError("Layer indices must be unique after resolving negative indices")
    return blocks, resolved


def _legacy_cache(past):
    if isinstance(past, tuple):
        return past
    if hasattr(past, "to_legacy_cache"):
        return past.to_legacy_cache()
    raise RuntimeError(f"Unsupported mutable KV cache type: {type(past).__name__}")


@torch.inference_mode()
def extract_one(model, tokenizer, prompt, layers, token_position="opening_delimiter",
                delimiter=" <<", device=None, prefill_mode="full", prefill_chunk_size=512):
    blocks, resolved = resolve_layers(model, layers)
    if device is None:
        embedding_getter = getattr(model, "get_input_embeddings", None)
        device = embedding_getter().weight.device if embedding_getter else next(model.parameters()).device
    device = torch.device(device)
    if prefill_mode not in {"full", "chunked"}:
        raise ValueError("prefill_mode must be 'full' or 'chunked'")
    if prefill_chunk_size < 1:
        raise ValueError("prefill_chunk_size must be positive")
    prompt_ids = tokenizer(prompt, add_special_tokens=True, return_tensors="pt").input_ids
    if token_position == "opening_delimiter":
        delimiter_ids = tokenizer(delimiter, add_special_tokens=False).input_ids
        if len(delimiter_ids) != 1:
            raise ValueError(f"Delimiter must be one token for supported extraction, got {delimiter_ids}")
        ids = torch.cat([prompt_ids, torch.tensor([delimiter_ids], dtype=torch.long)], dim=1)
        pos = ids.shape[1] - 1
    elif token_position == "prompt_last":
        ids, pos = prompt_ids, prompt_ids.shape[1] - 1
    else:
        raise ValueError("token_position must be prompt_last or opening_delimiter")

    captures = {}
    handles = []
    hook_states = []
    def hook_for(layer_index):
        state = {"start": 0}
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            start = state["start"]
            end = start + hidden.shape[1]
            if start <= pos < end:
                captures[layer_index] = hidden[:, pos - start, :].detach().to("cpu")
        return hook, state

    try:
        for layer_index in resolved:
            hook, state = hook_for(layer_index)
            hook_states.append(state)
            handles.append(blocks[layer_index].register_forward_hook(hook))
        chunk_size = ids.shape[1] if prefill_mode == "full" else prefill_chunk_size
        past = None
        for start in range(0, ids.shape[1], chunk_size):
            end = min(start + chunk_size, ids.shape[1])
            for state in hook_states:
                state["start"] = start
            chunk = ids[:, start:end].to(device)
            if prefill_mode == "full":
                model.model(input_ids=chunk, use_cache=False)
            else:
                positions = torch.arange(start, end, dtype=torch.long, device=device).unsqueeze(0)
                attention_mask = torch.ones((1, end), dtype=torch.long, device=device)
                output = model.model(input_ids=chunk, past_key_values=past, use_cache=True,
                                     return_dict=True, attention_mask=attention_mask,
                                     position_ids=positions)
                past = _legacy_cache(output.past_key_values)
                del output, positions, attention_mask
    finally:
        for handle in handles:
            handle.remove()
    if len(captures) != len(resolved):
        raise RuntimeError("One or more selected layer hooks did not capture the target token exactly")
    return {i: captures[i].squeeze(0) for i in resolved}, {
        "layer_indices": resolved,
        "layer_convention": "0-based decoder block output, post-block residual stream",
        "token_position": token_position, "selected_token_index": int(pos),
        "input_token_count": int(ids.shape[1]), "prefill_mode": prefill_mode,
        "prefill_chunk_size": prefill_chunk_size if prefill_mode == "chunked" else None,
        "human_choice_or_reward_in_input": False}


def extract_dataset(model, tokenizer, rows, layer_indices, prompt_column, variant, split=None,
                    token_position="opening_delimiter", output_dir="outputs/activations", shard_id="0", chunk_size=128,
                    model_id=None, model_revision=None, dtype=None, seed=42,
                    model_sharding="single", prefill_mode="full", prefill_chunk_size=512,
                    model_device_map=None, input_data_fingerprint=None, device=None):
    requested_layers = list(layer_indices)
    _blocks, layer_indices = resolve_layers(model, requested_layers)
    selected = [r for r in rows if split is None or r.get("split") == split]
    if not selected:
        raise ValueError("No real input rows matched; refusing to emit synthetic activations")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = [r.get("unique_prompt_id") for r in selected]
    prompt_digest = hashlib.sha256("".join(str(r[prompt_column]) for r in selected).encode("utf-8")).hexdigest()
    config = {"model_id": model_id, "model_revision": model_revision, "dtype": dtype,
        "model_sharding": model_sharding, "prefill_mode": prefill_mode,
        "prefill_chunk_size": prefill_chunk_size if prefill_mode == "chunked" else None,
        "model_device_map": model_device_map, "device": str(device), "layers": requested_layers,
        "resolved_layers": list(layer_indices),
        "token_position": token_position, "prompt_column": prompt_column, "prompt_variant": variant,
        "split": split, "selected_row_count": len(selected), "shard_id": str(shard_id),
        "chunk_size": chunk_size, "seed": seed}
    manifest = {"schema_version": 2, "config": config, "config_fingerprint": fingerprint(config),
        "input_fingerprints": {"input_data_sha256": input_data_fingerprint,
            "prompt_content_sha256": prompt_digest, "ordered_prompt_ids_sha256": fingerprint(ids)}}
    manifest["manifest_fingerprint"] = fingerprint(manifest)
    manifest_path = out / f"activation_run_shard_{shard_id}.manifest.json"
    existing_outputs = list(out.glob(f"layer_*_shard_{shard_id}_chunk_*.pt"))
    if existing_outputs and not manifest_path.exists():
        raise ValueError("Activation outputs exist without a run manifest; use a new output directory")
    write_or_validate_manifest(manifest_path, manifest)
    completed = set()
    id_file = out / f"activation_run_shard_{shard_id}.jsonl"
    if id_file.exists():
        for line in id_file.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if all((out / f"layer_{i}_shard_{shard_id}_chunk_{entry['chunk_index']:05d}.pt").exists()
                   for i in layer_indices):
                completed.update(entry["unique_prompt_ids"])
    pending = [r for r in selected if r.get("unique_prompt_id") not in completed]
    chunk_index = 0
    while (out / f"layer_{layer_indices[0]}_shard_{shard_id}_chunk_{chunk_index:05d}.pt").exists():
        chunk_index += 1
    total = 0
    for start in range(0, len(pending), chunk_size):
        batch = pending[start:start + chunk_size]
        tensors = {i: [] for i in layer_indices}
        metadata = []
        for row in batch:
            acts, _info = extract_one(model, tokenizer, row[prompt_column], layer_indices,
                token_position, prefill_mode=prefill_mode, prefill_chunk_size=prefill_chunk_size, device=device)
            for i, x in acts.items():
                tensors[i].append(x)
            metadata_fields = ("unique_prompt_id", "participant_group_id", "split", "experiment_id", "transcript_id",
                "game_id", "trial_id", "horizon", "information_condition", "target_human_choice",
                "arm_a_original_label", "arm_b_original_label", "reward_mean_difference", "information_difference",
                "side_difference", "more_informative_arm", "lower_observed_mean_arm", "is_psych101",
                "is_psych101_test", "is_exact_test_provenance_transcript")
            metadata.append({k: row.get(k) for k in metadata_fields if k in row})
        for i, xs in tensors.items():
            target = out / f"layer_{i}_shard_{shard_id}_chunk_{chunk_index:05d}.pt"
            tmp = target.with_suffix(target.suffix + ".tmp")
            torch.save(torch.stack(xs), tmp)
            os.replace(tmp, target)
        entry = {"chunk_index": chunk_index, "unique_prompt_ids": [m["unique_prompt_id"] for m in metadata],
            "metadata": metadata, "layer_indices": list(layer_indices),
            "layer_convention": "0-based decoder block output, post-block residual stream",
            "token_position": token_position, "selected_token_index_policy": "last prompt token or appended opening delimiter token",
            "human_choice_or_reward_in_input": False, "prompt_variant": variant, "model_id": model_id,
            "model_revision": model_revision, "dtype": dtype, "model_sharding": model_sharding,
            "prefill_mode": prefill_mode, "prefill_chunk_size": prefill_chunk_size if prefill_mode == "chunked" else None,
            "model_device_map": model_device_map}
        with id_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        total += len(batch)
        chunk_index += 1
    return len(selected), {"newly_extracted": total, "resumed_rows": len(completed), "manifest": str(manifest_path)}
