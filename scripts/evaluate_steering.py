#!/usr/bin/env python3
"""Paired frozen-model evaluation for an SAE feature intervention.

This runner is intentionally an experiment harness: it requires a user-supplied
SAE checkpoint and chosen feature IDs. It does not decide which features are
exploration-related, and it never fine-tunes Minitaur.
"""
from __future__ import annotations
import argparse, csv, json, math, sys, time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "artifacts" / "minitaur_baseline"))
from centaur_pipeline.sae import SparseAutoencoder
from centaur_pipeline.steering import SAESteeringHook
from centaur_pipeline.provenance import fingerprint
from evaluate_minitaur_baseline import _load_model, score_choice_pair, VARIANTS
from result_storage import RESULT_FIELDS, ResultSink


FINAL_SPLIT = "Final Steering Evaluation"
# Feature Validation is allowed for selection-time measurements (e.g. SAE splice-in
# KL/CE, strength choice) so they never touch the final held-out split.
STEERING_SPLITS = (FINAL_SPLIT, "Feature Validation")


def select_eligible_steering_contexts(contexts, baselines, prompt_variant, limit=0, split=FINAL_SPLIT):
    """Select matched, non-Psych-101 rows from one protected evaluation split."""
    if split not in STEERING_SPLITS:
        raise ValueError(f"Steering split must be one of {STEERING_SPLITS}, got {split!r}")
    selected = [r for r in contexts.values() if r.get("split") == split
                and str(r.get("is_psych101_test", "")).lower() not in {"true", "1", "yes"}
                and str(r.get("is_exact_test_provenance_transcript", "")).lower() not in {"true", "1", "yes"}
                and (r["unique_prompt_id"], prompt_variant) in baselines]
    return selected[:limit] if limit else selected


def additive_reference(sae, checkpoint, feature_ids, statistic="max"):
    """Per-feature scale for --mode add, from the checkpoint's held-out feature_stats.

    Returns (reference latent values, residual L2 norm moved per unit strength for each
    feature). Refuses features that never fired on the SAE's internal validation rows.
    """
    stats = checkpoint.get("feature_stats")
    if not stats or statistic not in stats:
        raise ValueError(f"SAE checkpoint has no feature_stats[{statistic!r}]; retrain with the current scripts/train_sae.py")
    ids = torch.as_tensor(feature_ids, dtype=torch.long)
    ref = torch.as_tensor(stats[statistic], dtype=torch.float32)[ids]
    bad = [f for f, v in zip(feature_ids, ref.tolist()) if not math.isfinite(v) or v <= 0]
    if bad:
        raise ValueError(f"Features {bad} have no positive feature_stats[{statistic!r}] (never fired on SAE validation rows)")
    scale = checkpoint.get("normalization", {}).get("scale")
    scale = torch.ones(sae.input_dim) if scale is None else torch.as_tensor(scale, dtype=torch.float32).cpu()
    columns = sae.decoder.weight.detach().float().cpu()[:, ids]            # [input_dim, n_features]
    residual_per_unit = ref * (scale[:, None] * columns).norm(dim=0)
    return ref, residual_per_unit


def check_intervention_step(token_position, branch_index):
    """With opening_delimiter the hook edits call 1, which must be the step whose logits give the choice."""
    if token_position == "opening_delimiter" and branch_index != 1:
        raise ValueError(f"Candidates share {branch_index} prefix tokens; the intervened ' <<' step is not "
                         "the branch step. Use candidates that differ right after the opening delimiter.")


def paired_branch_kl(baseline_probability_a, steered_probability_a, eps=1e-12):
    """KL(baseline || steered) between the two-way restricted branch distributions (nats)."""
    p = min(max(float(baseline_probability_a), eps), 1 - eps)
    q = min(max(float(steered_probability_a), eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts", required=True, type=Path)
    p.add_argument("--baseline", required=True, type=Path,
                   help="Completed baseline CSV for the same contexts and variant")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--layer", required=True, type=int)
    p.add_argument("--features", default="", help="Comma-separated SAE feature IDs (not used by reconstruction_only)")
    p.add_argument("--prompt-variant", choices=VARIANTS, default="full_prefix")
    p.add_argument("--model-id", default="marcelbinz/Llama-3.1-Minitaur-8B")
    p.add_argument("--revision", default="7e784a8933931f4e8a6954aa0d8dae5f5b0b764d")
    p.add_argument("--mode", choices=["amplify", "suppress", "ablate", "clamp_positive", "matched_random_feature",
                                       "reconstruction_only", "add"], required=True,
                   help="reconstruction_only replaces the residual with its SAE reconstruction (splice-in quality check)")
    p.add_argument("--strength", type=float, default=0.0,
                   help="amplify/suppress: multiplicative factor; add: multiple of --strength-reference")
    p.add_argument("--strength-reference", choices=["max", "p99", "p90", "p50"], default="max",
                   help="add mode: per-feature activation scale from the checkpoint's feature_stats")
    p.add_argument("--token-position", choices=["opening_delimiter", "prompt_last"], default="opening_delimiter",
                   help="Must match the position the SAE activations were extracted at")
    p.add_argument("--split", choices=STEERING_SPLITS, default=FINAL_SPLIT,
                   help="Feature Validation for selection-time checks; Final Steering Evaluation only for frozen settings")
    p.add_argument("--clamp-value", type=float)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--local-files-only", action="store_true")
    a = p.parse_args()

    if not a.contexts.is_file() or not a.baseline.is_file() or not a.checkpoint.is_file():
        raise FileNotFoundError("contexts, baseline, and SAE checkpoint must all exist")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no model download attempted")
    feats = [int(v) for v in a.features.split(",") if v.strip()]
    if a.mode == "reconstruction_only":
        if feats or a.strength != 0:
            raise ValueError("reconstruction_only takes no --features and requires --strength 0")
    elif not feats or len(set(feats)) != len(feats):
        raise ValueError("--features must contain unique integer IDs")

    with a.contexts.open(encoding="utf-8", newline="") as f:
        contexts = {r["unique_prompt_id"]: r for r in csv.DictReader(f)}
    with a.baseline.open(encoding="utf-8", newline="") as f:
        baselines = {(r["unique_prompt_id"], r["prompt_variant"]): r for r in csv.DictReader(f)}
    variant_column = VARIANTS[a.prompt_variant]
    selected = select_eligible_steering_contexts(contexts, baselines, a.prompt_variant, a.limit, a.split)
    if not selected:
        raise ValueError(f"No eligible {a.split} contexts overlap the baseline; refusing empty or non-held-out steering")
    for r in selected:
        b=baselines[(r["unique_prompt_id"],a.prompt_variant)]
        if b.get("model_id")!=a.model_id or b.get("model_revision")!=a.revision:
            raise ValueError(f"Baseline model/revision mismatch for {r['unique_prompt_id']}")
        if b.get("split")!=a.split:
            raise ValueError(f"Baseline row is not {a.split} data: {r['unique_prompt_id']}")

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    conf = ckpt["config"]
    sae = SparseAutoencoder(conf["input_dim"], conf["dictionary_size"], conf.get("top_k"), conf.get("l1_coefficient", 0.0))
    sae.load_state_dict(ckpt["model"]); sae.to(a.device).eval()
    norm = ckpt.get("normalization", {})
    center = norm.get("center"); scale = norm.get("scale")
    hook_kwargs = {"normalization_center": center, "normalization_scale": scale}
    if a.mode == "clamp_positive":
        if a.clamp_value is None:
            raise ValueError("clamp_positive requires a validation-derived --clamp-value")
        hook_kwargs["clamp_value"] = a.clamp_value
    strength_units = {}
    if a.mode == "add":
        ref, residual_per_unit = additive_reference(sae, ckpt, feats, a.strength_reference)
        hook_kwargs["add_reference"] = ref
        # Report the same strength in latent and residual units (one entry per feature).
        strength_units = {"strength_reference": a.strength_reference,
                          "latent_delta": [a.strength * v for v in ref.tolist()],
                          "residual_delta_l2": [abs(a.strength) * v for v in residual_per_unit.tolist()]}
    model, tokenizer = _load_model(a.model_id, a.revision, a.device,
        torch.bfloat16 if a.dtype == "bfloat16" else torch.float16, a.local_files_only, "sdpa")
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or not 0 <= a.layer < len(layers):
        raise ValueError(f"Layer {a.layer} is unavailable in loaded model")
    delimiter_ids = tokenizer(" <<", add_special_tokens=False).input_ids
    if a.token_position == "opening_delimiter" and len(delimiter_ids) != 1:
        raise ValueError(f"Opening delimiter must be one token, got {delimiter_ids}")
    if conf["input_dim"] != model.config.hidden_size:
        raise ValueError("SAE hidden dimension does not match Minitaur")
    for key, want in (("layer", a.layer), ("token_position", a.token_position), ("prompt_variant", a.prompt_variant)):
        have = conf.get(key)
        if have is None:
            raise ValueError(f"SAE checkpoint has no '{key}' metadata; retrain it with scripts/train_sae.py "
                             "--layer/--token-position/--prompt-variant")
        if have != want:
            raise ValueError(f"--{key.replace('_', '-')} {want!r} differs from the SAE checkpoint's {key} {have!r}")

    fields = RESULT_FIELDS + ["intervention_mode", "intervention_strength", "feature_ids", "sae_checkpoint_sha256", "paired_baseline_probability", "probability_delta", "paired_branch_kl"]
    sink = ResultSink(a.output, fields)
    run_info = {"model_id": a.model_id, "model_revision": a.revision, "dtype": a.dtype, "device": a.device,
                "split": a.split, "layer": a.layer, "token_position": a.token_position, "mode": a.mode, "strength": a.strength, "strength_units": strength_units, "features": feats,
                "prompt_variant": a.prompt_variant, "sae_config": conf,
                "context_ids": [r["unique_prompt_id"] for r in selected]}
    manifest_path = a.output.with_suffix(a.output.suffix + ".run.json")
    if a.output.exists() and a.output.stat().st_size and not manifest_path.exists():
        raise ValueError("Existing steering result has no run manifest; select a new output path to prevent mixed runs")
    manifest = {**run_info, "fingerprint": fingerprint(run_info)}
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Existing steering output manifest differs; choose a new output file")
    if not manifest_path.exists():
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    try:
        for n, r in enumerate(selected, 1):
            key = (r["unique_prompt_id"], a.prompt_variant)
            if key in sink.completed:
                continue
            started = time.time()
            try:
                # Intervene on exactly one forward pass: the prompt prefill's final token
                # (prompt_last) or the shared " <<" step whose logits give the choice
                # (opening_delimiter). Later candidate-token forwards are not modified.
                if a.token_position == "opening_delimiter":
                    for cand in (r["candidate_continuation_arm_a"], r["candidate_continuation_arm_b"]):
                        if tokenizer(cand, add_special_tokens=False).input_ids[:1] != delimiter_ids:
                            raise ValueError(f"Candidate {cand!r} does not start with the opening delimiter token")
                with SAESteeringHook(model, a.layer, sae, feats, a.mode, a.strength, token_index=-1,
                                     apply_on_call=1 if a.token_position == "opening_delimiter" else 0, **hook_kwargs):
                    score = score_choice_pair(model, tokenizer, r[variant_column],
                        r["candidate_continuation_arm_a"], r["candidate_continuation_arm_b"],
                        a.device, model.config.max_position_embeddings)
                check_intervention_step(a.token_position, score["branch_index"])
                b = baselines[key]
                base_p = float(b["arm_a_branch_probability_restricted"])
                p_a = float(score["branch_probability_a"])
                label_a, label_b = r["arm_a_original_label"], r["arm_b_original_label"]
                human = r["target_human_choice"]
                more = r.get("more_informative_arm") or ""
                lower = r.get("lower_observed_mean_arm") or ""
                choice = label_a if p_a >= float(score["branch_probability_b"]) else label_b
                human_p = p_a if human == label_a else float(score["branch_probability_b"]) if human == label_b else None
                row = {k: "" for k in fields}
                row.update({"unique_prompt_id": r["unique_prompt_id"], "experiment_id": r.get("experiment_id"),
                    "participant_group_id": r.get("participant_group_id"), "split": r.get("split"),
                    "horizon": r.get("horizon"), "information_condition": r.get("information_condition"),
                    "human_choice": human, "minitaur_choice": choice, "minitaur_choice_branch": choice,
                    "arm_a_original_label": label_a, "arm_b_original_label": label_b,
                    "arm_a_logit_at_branch": score["branch_logit_a"], "arm_b_logit_at_branch": score["branch_logit_b"],
                    "arm_a_branch_probability_restricted": p_a, "arm_b_branch_probability_restricted": score["branch_probability_b"],
                    "human_choice_branch_probability": human_p,
                    "human_choice_branch_nll": -math.log(max(human_p, 1e-300)) if human_p is not None else "",
                    "more_informative_arm": more,
                    "more_informative_arm_branch_probability": p_a if more == label_a else (score["branch_probability_b"] if more == label_b else ""),
                    "lower_observed_mean_arm": lower,
                    "lower_observed_mean_arm_branch_probability": p_a if lower == label_a else (score["branch_probability_b"] if lower == label_b else ""),
                    "choice_branch_vocabulary_mass": score["branch_vocabulary_mass"],
                    "arm_a_sequence_logprob": score["sequence_logprob_a"], "arm_b_sequence_logprob": score["sequence_logprob_b"],
                    "arm_a_sequence_choice_probability": score["sequence_probability_a"], "arm_b_sequence_choice_probability": score["sequence_probability_b"],
                    "prompt_variant": a.prompt_variant, "prompt_token_length": score["prompt_token_length"],
                    "model_id": a.model_id, "model_revision": a.revision, "dtype": a.dtype, "device": a.device,
                    "inference_seconds": time.time()-started, "inference_status": "ok",
                    "intervention_mode": a.mode, "intervention_strength": a.strength, "feature_ids": json.dumps(feats),
                    "sae_checkpoint_sha256": __import__("hashlib").sha256(a.checkpoint.read_bytes()).hexdigest(),
                    "paired_baseline_probability": base_p, "probability_delta": p_a-base_p,
                    "paired_branch_kl": paired_branch_kl(base_p, p_a)})
                sink.write(row)
            except Exception as exc:
                err = a.output.with_name(a.output.stem + "_failed.jsonl")
                with err.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"unique_prompt_id": r["unique_prompt_id"], "error": type(exc).__name__, "message": str(exc)}) + "\n")
                raise
            if n % 10 == 0:
                print(f"scored {n}/{len(selected)} contexts", flush=True)
    finally:
        sink.close()
    print(json.dumps({"status": "complete", "contexts": len(selected), "completed": len(sink.completed), "manifest": str(manifest_path)}, indent=2))

if __name__ == "__main__":
    main()
