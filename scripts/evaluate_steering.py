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
from centaur_pipeline.provenance import file_sha256, fingerprint
from centaur_pipeline.controls import parse_id_list, validate_frozen_fingerprint
from evaluate_minitaur_baseline import (_load_model, score_choice_pair, VARIANTS,
    validate_candidate_boundary)
from choice_probability import first_divergence
from model_sharding import model_input_device,reset_gpu_memory_stats,gpu_memory_report
from result_storage import RESULT_FIELDS, ResultSink


FINAL_SPLIT = "Final Steering Evaluation"
# Random-direction control j uses seed DIRECTION_SEED_BASE + j (fixed, recorded in the manifest).
DIRECTION_SEED_BASE = 10_000
N_DIRECTION_CONTROLS = 19
FROZEN_EXECUTION_FIELDS = ("mode", "strength_reference", "clamp_value", "layer", "token_position",
    "prompt_variant", "model_id", "model_revision", "dtype", "device", "model_sharding",
    "prefill_mode", "prefill_chunk_size")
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
    """Per-feature activation scale for --mode add and clamp_floor, from the checkpoint's
    feature_stats (computed over the whole outer SAE Training split).

    Returns (reference latent values, residual L2 norm moved per unit strength for each
    feature). Refuses features that never fired on the SAE Training rows.
    """
    stats = checkpoint.get("feature_stats")
    if not stats or statistic not in stats:
        raise ValueError(f"SAE checkpoint has no feature_stats[{statistic!r}]; retrain with the current scripts/train_sae.py")
    ids = torch.as_tensor(feature_ids, dtype=torch.long)
    ref = torch.as_tensor(stats[statistic], dtype=torch.float32)[ids]
    bad = [f for f, v in zip(feature_ids, ref.tolist()) if not math.isfinite(v) or v <= 0]
    if bad:
        raise ValueError(f"Features {bad} have no positive feature_stats[{statistic!r}] (never fired on SAE Training rows)")
    scale = checkpoint.get("normalization", {}).get("scale")
    scale = torch.ones(sae.input_dim) if scale is None else torch.as_tensor(scale, dtype=torch.float32).cpu()
    columns = sae.decoder.weight.detach().float().cpu()[:, ids]            # [input_dim, n_features]
    residual_per_unit = ref * (scale[:, None] * columns).norm(dim=0)
    return ref, residual_per_unit


def clamp_floor(sae, checkpoint, feature_ids, strength, statistic="max", clamp_value=None):
    """Latent floor c for clamp_floor (z' = max(z, c)) and its record for the manifest.

    Default: c_i = strength * feature_stats[statistic]_i, so strength k means "at least k x max".
    `clamp_value` instead gives one absolute floor for every feature; then strength must be 0.
    """
    if clamp_value is not None:
        if strength != 0:
            raise ValueError("Give either --strength (multiple of --strength-reference) or --clamp-value, not both")
        if not math.isfinite(clamp_value):
            raise ValueError("--clamp-value must be finite")
        return float(clamp_value), {"clamp_value_source": "absolute", "clamp_latent_value": [float(clamp_value)] * len(feature_ids)}
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("clamp_floor strength must be a finite multiple >= 0 of the reference")
    ref, _ = additive_reference(sae, checkpoint, feature_ids, statistic)
    floor = strength * ref
    return floor, {"clamp_value_source": "strength_x_reference", "strength_reference": statistic,
                   "clamp_latent_value": floor.tolist()}


def resolve_control_run(controls, target_feats, control_index, checkpoint_sha256, frozen_sha256=None):
    """Features to steer for feature-control run `control_index` from a select_matched_controls.py file.

    The file must have been built for exactly these targets and this SAE checkpoint, so a
    control run can never be paired with the wrong target. Returns (features, run_info entries).
    """
    recorded = controls.get("controls_fingerprint")
    payload = {k: v for k, v in controls.items() if k != "controls_fingerprint"}
    if not isinstance(recorded, str) or recorded != fingerprint(payload):
        raise ValueError("Controls fingerprint is missing or invalid")
    if controls.get("target_feature_ids") != list(target_feats):
        raise ValueError(f"Controls file targets {controls.get('target_feature_ids')} differ from --features {list(target_feats)}")
    if controls.get("sae_checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Controls file was built from a different SAE checkpoint")
    if frozen_sha256 is not None and controls.get("frozen_file_sha256") != frozen_sha256:
        raise ValueError("Controls file was built from a different frozen discovery file")
    sets = controls.get("control_sets") or []
    if not 0 <= control_index < len(sets):
        raise ValueError(f"--control-index must be in [0, {len(sets) - 1}]")
    feats = [int(f) for f in sets[control_index]]
    all_controls = [int(f) for control_set in sets for f in control_set]
    if (len(feats) != len(target_feats) or len(set(feats)) != len(feats)
            or set(feats) & set(target_feats) or len(set(all_controls)) != len(all_controls)):
        raise ValueError("Control set must have one non-target feature per target")
    return feats, {"run_role": "feature_control", "control_index": control_index,
                   "control_targets": list(target_feats), "controls_fingerprint": controls.get("controls_fingerprint")}


def targets_from_frozen(frozen, outcome, requested=()):
    """Target feature IDs for `outcome` from C's frozen discovery file (only validated features).

    With `requested`, those IDs are used but each must be a validated feature of the outcome.
    Returns (feature IDs, manifest entries with the expected direction of each feature).
    """
    validate_frozen_fingerprint(frozen)
    by_outcome = frozen.get("feature_ids_by_outcome") or {}
    if outcome not in by_outcome:
        raise ValueError(f"Frozen file has no outcome {outcome!r}; has {sorted(by_outcome)}")
    value = by_outcome[outcome]
    validated = parse_id_list(value)
    if len(set(validated)) != len(validated):
        raise ValueError(f"Frozen {outcome} features contain duplicate IDs")
    feats = parse_id_list(requested) if requested else validated
    if len(set(feats)) != len(feats):
        raise ValueError("Requested feature IDs must be unique")
    if not feats:
        raise ValueError(f"No validated {outcome} features in the frozen file; nothing to steer")
    extra = [f for f in feats if f not in validated]
    if extra:
        raise ValueError(f"Features {extra} are not validated {outcome} features in the frozen file")
    directions = {}
    for feature in frozen.get("features", []):
        if feature.get("outcome") == outcome:
            try:
                direction = int(feature["expected_direction"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Frozen feature {feature.get('feature_id')} has no valid expected_direction")
            if direction not in (-1, 1):
                raise ValueError(f"Frozen feature {feature.get('feature_id')} expected_direction must be -1 or +1")
            directions[int(feature["feature_id"])] = direction
    missing_directions = [f for f in feats if f not in directions]
    if missing_directions:
        raise ValueError(f"Frozen features {missing_directions} have no validated direction metadata")
    return feats, {"frozen_outcome": outcome, "expected_direction": {str(f): directions.get(f) for f in feats},
                   "frozen_fingerprint": frozen.get("frozen_fingerprint")}


def validate_final_settings_document(document, runtime):
    """Fail closed unless Final settings came from a completed validation decision."""
    if not isinstance(document, dict):
        raise ValueError("Frozen settings must be a JSON object")
    recorded = document.get("decision_fingerprint")
    payload = {k: v for k, v in document.items() if k != "decision_fingerprint"}
    if not isinstance(recorded, str) or recorded != fingerprint(payload):
        raise ValueError("Frozen settings decision fingerprint is missing or invalid")
    config = document.get("frozen_configuration")
    if not isinstance(config, dict):
        raise ValueError("Frozen settings have no validation configuration")
    if document.get("selected_strength") is None or config.get("selected_strength") != document.get("selected_strength"):
        raise ValueError("Validation did not select a frozen strength")
    if not document.get("selected_level_passed") or config.get("validation_split") != "Feature Validation":
        raise ValueError("Configuration was not selected successfully on Feature Validation")
    sources = config.get("validation_run_manifest_fingerprints")
    if (not isinstance(sources, list) or len(sources) != 39
            or any(not isinstance(x, str) or not x for x in sources)):
        raise ValueError("Frozen settings require one target and all 38 Feature Validation control manifests")
    if len(set(sources)) != 39:
        raise ValueError("Frozen settings validation run manifest fingerprints must be unique")
    required = FROZEN_EXECUTION_FIELDS + ("target_feature_ids", "outcome", "expected_direction",
        "selected_strength", "contexts_csv_sha256", "sae_checkpoint_sha256", "frozen_file_sha256",
        "frozen_fingerprint", "control_fingerprints", "direction_control_seeds",
        "validation_baseline_sha256", "validation_baseline_manifest_fingerprint",
        "validation_split_ids_fingerprint")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Frozen settings are incomplete: {missing}")
    for key in ("validation_baseline_sha256", "validation_baseline_manifest_fingerprint", "validation_split_ids_fingerprint"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"Frozen settings have invalid validation provenance: {key}")
    if len(config["control_fingerprints"]) != 1 or not config["control_fingerprints"][0]:
        raise ValueError("Frozen settings lack the matched-control provenance fingerprint")
    if config["direction_control_seeds"] != [DIRECTION_SEED_BASE + i for i in range(N_DIRECTION_CONTROLS)]:
        raise ValueError("Frozen settings direction-control seeds are invalid")
    checked = FROZEN_EXECUTION_FIELDS + ("target_feature_ids", "outcome", "expected_direction", "contexts_csv_sha256",
        "sae_checkpoint_sha256", "frozen_file_sha256", "frozen_fingerprint")
    mismatches = {key: (config.get(key), runtime.get(key)) for key in checked
        if config.get(key) != runtime.get(key)}
    if mismatches:
        raise ValueError(f"Final invocation differs from Feature Validation frozen settings: {mismatches}")
    return config


def require_final_configuration(split, frozen, outcome, frozen_settings, features):
    if split == FINAL_SPLIT:
        if frozen is None or outcome is None or frozen_settings is None:
            raise ValueError("Final Steering Evaluation requires --frozen, --outcome, and --frozen-settings")
        if features:
            raise ValueError("Final Steering Evaluation rejects manual --features; use all features from the frozen outcome")
    elif frozen_settings is not None:
        raise ValueError("--frozen-settings is only used for Final Steering Evaluation")


def resolve_final_overrides(config, strength, strength_reference, clamp_value):
    selected_strength=float(config["selected_strength"])
    if strength is not None and strength!=selected_strength:
        raise ValueError("--strength differs from the Feature Validation frozen strength")
    if strength_reference is not None and strength_reference!=config["strength_reference"]:
        raise ValueError("--strength-reference differs from the Feature Validation frozen reference")
    if clamp_value!=config["clamp_value"]:
        raise ValueError("--clamp-value differs from the Feature Validation frozen configuration")
    return selected_strength,config["strength_reference"]


def resolve_final_control_file(controls, target_feats, control_index, checkpoint_sha256,
                               frozen_sha256, final_config):
    feats,info=resolve_control_run(controls,target_feats,control_index,checkpoint_sha256,frozen_sha256)
    if info.get("controls_fingerprint") not in final_config["control_fingerprints"]:
        raise ValueError("Control file fingerprint was not part of the Feature Validation frozen decision")
    return feats,info


def zero_strength_is_neutral_run(mode, strength, clamp_value=None):
    """True if this run must reproduce the matched baseline exactly (checked row by row).

    At strength 0, amplify/suppress/add leave the latents unchanged, and clamp_floor raises them to
    max(z, 0 x reference) = z (SAE latents are >= 0). A clamp_floor run with an absolute
    --clamp-value is not neutral. Feature and random-direction controls use the target's mode and
    strength, so the same rule covers them.
    """
    if strength != 0:
        return False
    if mode == "clamp_floor":
        return clamp_value is None
    return mode in {"amplify", "suppress", "add"}


def resolve_direction_control(target_mode, control_index, target_feats):
    """Hook settings for random-direction control `control_index` of a target run (C-03)."""
    if target_mode == "reconstruction_only":
        raise ValueError("reconstruction_only has no target change to match")
    if not 0 <= control_index < N_DIRECTION_CONTROLS:
        raise ValueError(f"--direction-control-index must be in [0, {N_DIRECTION_CONTROLS - 1}]")
    seed = DIRECTION_SEED_BASE + control_index
    return ({"target_mode": target_mode, "direction_seed": seed},
            {"run_role": "direction_control", "control_index": control_index, "control_targets": list(target_feats),
             "direction_seed": seed, "direction_rule": "seeded unit direction, per-row L2 norm equal to the target change"})


def check_intervention_step(token_position, branch_index):
    """Opening-delimiter intervention must predict the first diverging choice token."""
    if token_position == "opening_delimiter" and branch_index != 1:
        raise ValueError(f"Candidates share {branch_index} prefix tokens; the intervened ' <<' step is not "
                         "the branch step. Use candidates that differ right after the opening delimiter.")


def paired_branch_kl(baseline_probability_a, steered_probability_a, eps=1e-12):
    """KL(baseline || steered) between the two-way restricted branch distributions (nats)."""
    p = min(max(float(baseline_probability_a), eps), 1 - eps)
    q = min(max(float(steered_probability_a), eps), 1 - eps)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

def validated_scoring_metadata(score, candidate_ids_a, candidate_ids_b, branch_index, baseline_row):
    """Fail closed unless scorer, local tokenization, and paired baseline agree."""
    def baseline_ids(field):
        try:
            value = json.loads(baseline_row[field])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Paired baseline is missing valid {field} metadata") from exc
        if not isinstance(value, list) or any(type(token) is not int for token in value):
            raise ValueError(f"Paired baseline {field} must be a JSON array of integer token IDs")
        return value

    def baseline_int(field):
        try:
            value = int(baseline_row[field])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Paired baseline is missing valid {field} metadata") from exc
        return value

    expected_a, expected_b = list(candidate_ids_a), list(candidate_ids_b)
    if not isinstance(branch_index, int) or branch_index < 0 or branch_index >= min(len(expected_a), len(expected_b)):
        raise ValueError("Validated branch index is outside the candidate token sequences")
    actual_a, actual_b = score.get("candidate_ids_a"), score.get("candidate_ids_b")
    actual_branch = score.get("branch_index")
    baseline_a = baseline_ids("arm_a_continuation_token_ids")
    baseline_b = baseline_ids("arm_b_continuation_token_ids")
    baseline_branch = baseline_int("choice_branch_token_index")
    for name, actual, expected in (("scorer arm A", actual_a, expected_a),
                                   ("scorer arm B", actual_b, expected_b),
                                   ("baseline arm A", baseline_a, expected_a),
                                   ("baseline arm B", baseline_b, expected_b)):
        if actual != expected:
            raise ValueError(f"{name} candidate token IDs disagree with validated tokenization")
    if actual_branch != branch_index or baseline_branch != branch_index:
        raise ValueError("Scorer or paired baseline branch index disagrees with validated candidate tokens")
    if score.get("branch_token_a") != expected_a[branch_index] or score.get("branch_token_b") != expected_b[branch_index]:
        raise ValueError("Scorer branch token IDs disagree with validated candidate tokens")
    if score.get("branch_token_count_a") != len(expected_a) or score.get("branch_token_count_b") != len(expected_b):
        raise ValueError("Scorer candidate token counts disagree with validated candidate tokens")
    for field, expected in (("choice_branch_arm_a_token_id", expected_a[branch_index]),
                            ("choice_branch_arm_b_token_id", expected_b[branch_index]),
                            ("choice_branch_token_count_a", len(expected_a)),
                            ("choice_branch_token_count_b", len(expected_b))):
        if baseline_int(field) != expected:
            raise ValueError(f"Paired baseline {field} disagrees with validated candidate tokens")
    # Serialize actual scorer output using the baseline evaluator's convention.
    return {
        "arm_a_continuation_token_ids": json.dumps(actual_a),
        "arm_b_continuation_token_ids": json.dumps(actual_b),
        "choice_branch_token_index": actual_branch,
        "choice_branch_arm_a_token_id": score["branch_token_a"],
        "choice_branch_arm_b_token_id": score["branch_token_b"],
        "choice_branch_token_count_a": score["branch_token_count_a"],
        "choice_branch_token_count_b": score["branch_token_count_b"],
        "boundary_status": score["boundary_status"],
        "max_input_tokens": score["max_input_tokens"],
    }


def validate_baseline_manifest(baseline_path, contexts_fingerprint, expected_settings):
    """Validate evaluator or merged-shard provenance before Steering consumes a CSV."""
    baseline_path = Path(baseline_path)
    manifest_path = baseline_path.with_suffix(baseline_path.suffix + ".manifest.json")
    if not manifest_path.is_file():
        raise ValueError("Baseline run manifest is required to verify matched execution settings")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest.get("config")
    if not isinstance(config, dict):
        raise ValueError("Baseline manifest has no execution config")
    if manifest.get("config_fingerprint") != fingerprint(config):
        raise ValueError("Baseline manifest config fingerprint is invalid")
    signed = {key: manifest.get(key) for key in (
        "schema_version", "config", "config_fingerprint", "input_fingerprints", "git_commit", "synthetic_mode")}
    if manifest.get("manifest_fingerprint") != fingerprint(signed):
        raise ValueError("Baseline manifest fingerprint is invalid")
    if manifest.get("input_fingerprints", {}).get("contexts_csv_sha256") != contexts_fingerprint:
        raise ValueError("Baseline contexts fingerprint differs from the supplied contexts file")
    mismatches = {key: (config.get(key), value) for key, value in expected_settings.items()
                  if config.get(key) != value}
    if mismatches:
        raise ValueError(f"Baseline and steering execution settings differ: {mismatches}")
    source_config = manifest.get("source_experiment_config")
    if source_config is None:
        source_config = {key: value for key, value in config.items() if key != "shard_index"}
    expected_experiment = fingerprint({"config": source_config,
        "input_fingerprints": manifest.get("input_fingerprints", {})})
    if manifest.get("experiment_fingerprint") != expected_experiment:
        raise ValueError("Baseline experiment fingerprint is invalid")
    allowed_row_fingerprints = set(manifest.get("merged_source_config_fingerprints", []))
    if allowed_row_fingerprints:
        merge_signed = {key: manifest.get(key) for key in (
            "manifest_fingerprint", "experiment_fingerprint", "source_experiment_config",
            "merged_source_config_fingerprints", "source_manifests")}
        if manifest.get("merge_manifest_fingerprint") != fingerprint(merge_signed):
            raise ValueError("Merged baseline shard provenance fingerprint is invalid")
    if not allowed_row_fingerprints:
        allowed_row_fingerprints = {manifest["config_fingerprint"]}
    with baseline_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "config_fingerprint" not in (reader.fieldnames or []):
            raise ValueError("Baseline CSV has no row config fingerprints")
        for row in reader:
            if row.get("config_fingerprint") not in allowed_row_fingerprints:
                raise ValueError("Baseline CSV contains a row whose config fingerprint is not in its manifest")
    return manifest, manifest_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts", required=True, type=Path)
    p.add_argument("--baseline", required=True, type=Path,
                   help="Completed baseline CSV for the same contexts and variant")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--layer", required=True, type=int)
    p.add_argument("--features", default="", help="Comma-separated SAE feature IDs (not used by reconstruction_only); "
                   "with --frozen, a subset of the validated features")
    p.add_argument("--frozen", type=Path, help="C's frozen discovery JSON; targets come from feature_ids_by_outcome[--outcome]")
    p.add_argument("--frozen-settings", type=Path,
                   help="write-once Feature Validation decision JSON required for Final Steering Evaluation")
    p.add_argument("--outcome", choices=["directed", "random"], help="which frozen outcome's features to steer (with --frozen)")
    p.add_argument("--prompt-variant", choices=VARIANTS, default="full_prefix")
    p.add_argument("--model-id", default="marcelbinz/Llama-3.1-Minitaur-8B")
    p.add_argument("--revision", default="7e784a8933931f4e8a6954aa0d8dae5f5b0b764d")
    p.add_argument("--mode", choices=["amplify", "suppress", "ablate", "clamp_floor",
                                       "reconstruction_only", "add"], required=True,
                   help="reconstruction_only replaces the residual with its SAE reconstruction (splice-in quality check)")
    p.add_argument("--strength", type=float, default=None,
                   help="amplify/suppress: multiplicative factor; add/clamp_floor: multiple k of --strength-reference")
    p.add_argument("--strength-reference", choices=["max", "p99", "p90", "p50"], default=None,
                   help="add/clamp_floor: per-feature activation scale from the checkpoint's feature_stats")
    p.add_argument("--token-position", choices=["opening_delimiter", "prompt_last"], default="opening_delimiter",
                   help="Must match the position the SAE activations were extracted at")
    p.add_argument("--split", choices=STEERING_SPLITS, default=FINAL_SPLIT,
                   help="Feature Validation for selection-time checks; Final Steering Evaluation only for frozen settings")
    p.add_argument("--clamp-value", type=float,
                   help="clamp_floor only: one absolute latent floor for all features, instead of --strength x reference")
    p.add_argument("--controls", type=Path, help="select_matched_controls.py output; run a matched feature control instead of the targets")
    p.add_argument("--control-index", type=int, help="which control set (0..n-1) to run with --controls")
    p.add_argument("--direction-control-index", type=int,
                   help="run random-direction control j (0..18): same per-row residual change size as the target run")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--model-sharding", choices=["single", "two-gpu"], default="single")
    p.add_argument("--prefill-mode", choices=["full", "chunked"], default="full")
    p.add_argument("--prefill-chunk-size", type=int, default=512)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--local-files-only", action="store_true")
    a = p.parse_args()

    if a.prefill_chunk_size < 1:
        raise ValueError("--prefill-chunk-size must be at least 1")
    if a.model_sharding == "two-gpu" and a.device != "cuda":
        raise ValueError("Two-GPU mode requires --device cuda")

    if not a.contexts.is_file() or not a.baseline.is_file() or not a.checkpoint.is_file():
        raise FileNotFoundError("contexts, baseline, and SAE checkpoint must all exist")
    if a.frozen_settings is not None and not a.frozen_settings.is_file():
        raise FileNotFoundError(f"Frozen settings decision does not exist: {a.frozen_settings}")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no model download attempted")
    feats = [int(v) for v in a.features.split(",") if v.strip()]
    require_final_configuration(a.split,a.frozen,a.outcome,a.frozen_settings,a.features)
    frozen_info = {}
    if (a.frozen is None) != (a.outcome is None):
        raise ValueError("--frozen and --outcome must be given together")
    if a.frozen is not None:
        if a.mode == "reconstruction_only":
            raise ValueError("reconstruction_only takes no target features")
        feats, frozen_info = targets_from_frozen(json.loads(a.frozen.read_text(encoding="utf-8")), a.outcome, feats)
        frozen_info["frozen_sha256"] = file_sha256(a.frozen)
    final_frozen_config = None
    if a.split == FINAL_SPLIT:
        direction_values = set(frozen_info["expected_direction"].values())
        if len(direction_values) != 1:
            raise ValueError("Final target features must share one frozen expected direction")
        runtime = {"mode": a.mode, "strength_reference": a.strength_reference or "max",
            "clamp_value": a.clamp_value, "layer": a.layer, "token_position": a.token_position,
            "prompt_variant": a.prompt_variant, "model_id": a.model_id, "model_revision": a.revision,
            "dtype": a.dtype, "device": a.device, "model_sharding": a.model_sharding,
            "prefill_mode": a.prefill_mode, "prefill_chunk_size": a.prefill_chunk_size,
            "target_feature_ids": feats, "outcome": a.outcome, "expected_direction": next(iter(direction_values)),
            "contexts_csv_sha256": file_sha256(a.contexts),
            "sae_checkpoint_sha256": file_sha256(a.checkpoint), "frozen_file_sha256": frozen_info["frozen_sha256"],
            "frozen_fingerprint": frozen_info["frozen_fingerprint"]}
        final_frozen_config = validate_final_settings_document(
            json.loads(a.frozen_settings.read_text(encoding="utf-8")), runtime)
        selected_strength,a.strength_reference=resolve_final_overrides(final_frozen_config,
            a.strength,a.strength_reference,a.clamp_value)
        a.strength = selected_strength
    if a.strength is None:
        a.strength = 0.0
    if a.strength_reference is None:
        a.strength_reference = "max"
    if a.mode == "reconstruction_only":
        if feats or a.strength != 0:
            raise ValueError("reconstruction_only takes no --features and requires --strength 0")
    elif not feats or len(set(feats)) != len(feats):
        raise ValueError("--features must contain unique integer IDs")
    if (a.controls is None) != (a.control_index is None):
        raise ValueError("--controls and --control-index must be given together")
    if a.controls is not None and a.direction_control_index is not None:
        raise ValueError("Use either --controls (feature control) or --direction-control-index, not both")
    if a.controls is not None and a.mode == "reconstruction_only":
        raise ValueError("reconstruction_only has no target features to control for")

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
    ckpt_sha256 = file_sha256(a.checkpoint)
    role_info = {"run_role": "target" if feats else "reconstruction_only"}
    if a.controls is not None:
        controls_doc=json.loads(a.controls.read_text(encoding="utf-8"))
        if final_frozen_config is not None:
            feats,role_info=resolve_final_control_file(controls_doc,feats,a.control_index,ckpt_sha256,
                frozen_info["frozen_sha256"],final_frozen_config)
        else:
            feats,role_info=resolve_control_run(controls_doc,feats,a.control_index,ckpt_sha256)
    conf = ckpt["config"]
    sae = SparseAutoencoder(conf["input_dim"], conf["dictionary_size"], conf.get("top_k"), conf.get("l1_coefficient", 0.0))
    sae.load_state_dict(ckpt["model"])
    norm = ckpt.get("normalization", {})
    center = norm.get("center"); scale = norm.get("scale")
    hook_kwargs = {"normalization_center": center, "normalization_scale": scale}
    strength_units = {}
    if a.mode == "clamp_floor":
        hook_kwargs["clamp_value"], strength_units = clamp_floor(sae, ckpt, feats, a.strength, a.strength_reference, a.clamp_value)
    elif a.clamp_value is not None:
        raise ValueError("--clamp-value is only used with --mode clamp_floor")
    if a.mode == "add":
        ref, residual_per_unit = additive_reference(sae, ckpt, feats, a.strength_reference)
        hook_kwargs["add_reference"] = ref
        # Report the same strength in latent and residual units (one entry per feature).
        strength_units = {"strength_reference": a.strength_reference,
                          "latent_delta": [a.strength * v for v in ref.tolist()],
                          "residual_delta_l2": [abs(a.strength) * v for v in residual_per_unit.tolist()]}
    hook_mode = a.mode
    if a.direction_control_index is not None:
        extra, role_info = resolve_direction_control(a.mode, a.direction_control_index, feats)
        hook_kwargs.update(extra); hook_mode = "random_direction"
    model, tokenizer = _load_model(a.model_id, a.revision, a.device,
        torch.bfloat16 if a.dtype == "bfloat16" else torch.float16, a.local_files_only, "sdpa",
        model_sharding=a.model_sharding)
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or not 0 <= a.layer < len(layers):
        raise ValueError(f"Layer {a.layer} is unavailable in loaded model")
    input_device = model_input_device(model)
    model_device_map = getattr(model, "hf_device_map", None)
    if model_device_map is not None:
        model_device_map = {key: str(value) for key, value in model_device_map.items()}
    layer_device = next(layers[a.layer].parameters()).device
    sae.to(device=layer_device, dtype=torch.float32).eval()
    if a.model_sharding == "two-gpu":
        active_gpu_indices = [0, 1]
    elif a.device.startswith("cuda"):
        active_gpu_indices = [input_device.index if input_device.index is not None else torch.cuda.current_device()]
    else:
        active_gpu_indices = []
    gpu_memory_peaks = gpu_memory_report(active_gpu_indices)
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

    contexts_fingerprint = file_sha256(a.contexts)
    expected_baseline_settings = {"model_id": a.model_id, "model_revision": a.revision, "dtype": a.dtype,
        "device": a.device, "model_sharding": a.model_sharding, "prefill_mode": a.prefill_mode,
        "prefill_chunk_size": a.prefill_chunk_size if a.prefill_mode == "chunked" else None,
        "model_device_map": model_device_map}
    baseline_manifest, baseline_manifest_path = validate_baseline_manifest(
        a.baseline, contexts_fingerprint, {**expected_baseline_settings, "split_filter": a.split})

    zero_strength_is_neutral = zero_strength_is_neutral_run(a.mode, a.strength, a.clamp_value)
    fields = RESULT_FIELDS + ["intervention_mode", "intervention_strength", "feature_ids", "sae_checkpoint_sha256", "paired_baseline_probability", "probability_delta", "paired_branch_kl", "run_role", "residual_delta_l2"]
    run_info = {"model_id": a.model_id, "model_revision": a.revision, "dtype": a.dtype, "device": a.device,
                "model_sharding": a.model_sharding, "prefill_mode": a.prefill_mode,
                "prefill_chunk_size": a.prefill_chunk_size if a.prefill_mode == "chunked" else None,
                "model_device_map": model_device_map, "input_device": str(input_device),
                "split": a.split, "layer": a.layer, "token_position": a.token_position, "mode": a.mode,
                "strength": a.strength, "strength_reference": a.strength_reference, "clamp_value": a.clamp_value,
                "frozen_settings_sha256": file_sha256(a.frozen_settings) if a.frozen_settings else None,
                "strength_units": strength_units, "features": feats, **role_info, **frozen_info,
                "prompt_variant": a.prompt_variant, "sae_config": conf,
                "input_fingerprints": {"contexts_csv_sha256": contexts_fingerprint,
                    "baseline_csv_sha256": file_sha256(a.baseline),
                    "sae_checkpoint_sha256": file_sha256(a.checkpoint)},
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
    sink = ResultSink(a.output, fields)

    try:
        for n, r in enumerate(selected, 1):
            key = (r["unique_prompt_id"], a.prompt_variant)
            if key in sink.completed:
                continue
            started = time.time()
            try:
                if active_gpu_indices:
                    reset_gpu_memory_stats(active_gpu_indices)
                # Intervene on exactly one forward pass: the prompt prefill's final token
                # (prompt_last) or the shared " <<" step whose logits give the choice
                # (opening_delimiter). Later candidate-token forwards are not modified.
                if a.token_position == "opening_delimiter":
                    for cand in (r["candidate_continuation_arm_a"], r["candidate_continuation_arm_b"]):
                        if tokenizer(cand, add_special_tokens=False).input_ids[:1] != delimiter_ids:
                            raise ValueError(f"Candidate {cand!r} does not start with the opening delimiter token")
                prompt_ids, candidate_ids_a = validate_candidate_boundary(tokenizer, r[variant_column],
                    r["candidate_continuation_arm_a"])
                prompt_ids_b, candidate_ids_b = validate_candidate_boundary(tokenizer, r[variant_column],
                    r["candidate_continuation_arm_b"])
                if prompt_ids != prompt_ids_b:
                    raise ValueError("Candidate prompt token IDs differ")
                branch_index = first_divergence(candidate_ids_a, candidate_ids_b)
                check_intervention_step(a.token_position, branch_index)
                prefill_calls = (math.ceil(len(prompt_ids) / a.prefill_chunk_size)
                    if a.prefill_mode == "chunked" else 1)
                expected_hook_call = (prefill_calls - 1 if a.token_position == "prompt_last"
                    else prefill_calls + branch_index - 1)
                with SAESteeringHook(model, a.layer, sae, feats, hook_mode, a.strength, token_index=-1,
                                     apply_on_call=expected_hook_call, **hook_kwargs) as steering_hook:
                    score = score_choice_pair(model, tokenizer, r[variant_column],
                        r["candidate_continuation_arm_a"], r["candidate_continuation_arm_b"],
                        input_device, model.config.max_position_embeddings,
                        prefill_mode=a.prefill_mode, prefill_chunk_size=a.prefill_chunk_size)
                steering_hook.assert_applied_once(expected_hook_call)
                if score["branch_index"] != branch_index or score["prefill_forward_count"] != prefill_calls:
                    raise RuntimeError("Steering target position disagrees with the scoring branch/prefill trace")
                b = baselines[key]
                scoring_metadata = validated_scoring_metadata(
                    score, candidate_ids_a, candidate_ids_b, branch_index, b)
                for gpu_name, stats in gpu_memory_report(active_gpu_indices).items():
                    previous = gpu_memory_peaks.setdefault(gpu_name, {})
                    for metric, value in stats.items():
                        previous[metric] = max(previous.get(metric, 0), value)
                base_p = float(b["arm_a_branch_probability_restricted"])
                p_a = float(score["branch_probability_a"])
                if zero_strength_is_neutral and abs(p_a - base_p) > 1e-5:
                    raise RuntimeError(f"Zero-strength steering diverged from matched baseline by {abs(p_a-base_p):.3g}")
                label_a, label_b = r["arm_a_original_label"], r["arm_b_original_label"]
                human = r["target_human_choice"]
                more = r.get("more_informative_arm") or ""
                lower = r.get("lower_observed_mean_arm") or ""
                choice = label_a if p_a >= float(score["branch_probability_b"]) else label_b
                human_p = p_a if human == label_a else float(score["branch_probability_b"]) if human == label_b else None
                sequence_choice = label_a if score["sequence_probability_a"] >= score["sequence_probability_b"] else label_b
                human_sequence_p = (score["sequence_probability_a"] if human == label_a else
                                    score["sequence_probability_b"] if human == label_b else None)
                more_sequence_p = (score["sequence_probability_a"] if more == label_a else
                                   score["sequence_probability_b"] if more == label_b else "")
                lower_sequence_p = (score["sequence_probability_a"] if lower == label_a else
                                    score["sequence_probability_b"] if lower == label_b else "")
                row = {k: "" for k in fields}
                row.update({"unique_prompt_id": r["unique_prompt_id"], "experiment_id": r.get("experiment_id"),
                    "participant_group_id": r.get("participant_group_id"), "split": r.get("split"),
                    "horizon": r.get("horizon"), "information_condition": r.get("information_condition"),
                    "human_choice": human, "minitaur_choice": choice, "minitaur_choice_branch": choice,
                    "minitaur_choice_sequence": sequence_choice,
                    "arm_a_original_label": label_a, "arm_b_original_label": label_b,
                    "arm_a_logit_at_branch": score["branch_logit_a"], "arm_b_logit_at_branch": score["branch_logit_b"],
                    "arm_a_branch_probability_restricted": p_a, "arm_b_branch_probability_restricted": score["branch_probability_b"],
                    "human_choice_branch_probability": human_p,
                    "human_choice_branch_nll": -math.log(max(human_p, 1e-300)) if human_p is not None else "",
                    "human_choice_sequence_probability": human_sequence_p,
                    "human_choice_sequence_nll": -math.log(max(human_sequence_p, 1e-300)) if human_sequence_p is not None else "",
                    "more_informative_arm": more,
                    "more_informative_arm_branch_probability": p_a if more == label_a else (score["branch_probability_b"] if more == label_b else ""),
                    "more_informative_arm_sequence_probability": more_sequence_p,
                    "lower_observed_mean_arm": lower,
                    "lower_observed_mean_arm_branch_probability": p_a if lower == label_a else (score["branch_probability_b"] if lower == label_b else ""),
                    "lower_observed_mean_arm_sequence_probability": lower_sequence_p,
                    "choice_branch_vocabulary_mass": score["branch_vocabulary_mass"],
                    "arm_a_sequence_logprob": score["sequence_logprob_a"], "arm_b_sequence_logprob": score["sequence_logprob_b"],
                    "arm_a_sequence_choice_probability": score["sequence_probability_a"], "arm_b_sequence_choice_probability": score["sequence_probability_b"],
                    "prompt_variant": a.prompt_variant, "prompt_token_length": score["prompt_token_length"],
                    **scoring_metadata,
                    "model_id": a.model_id, "model_revision": a.revision, "dtype": a.dtype, "device": a.device,
                    "inference_seconds": time.time()-started, "inference_status": "ok",
                    "intervention_mode": a.mode, "intervention_strength": a.strength, "feature_ids": json.dumps(feats),
                    "sae_checkpoint_sha256": ckpt_sha256,
                    "paired_baseline_probability": base_p, "probability_delta": p_a-base_p,
                    "paired_branch_kl": paired_branch_kl(base_p, p_a),
                    "run_role": role_info["run_role"], "residual_delta_l2": steering_hook.last_delta_l2})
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
    print(json.dumps({"status": "complete", "contexts": len(selected), "completed": len(sink.completed),
                      "manifest": str(manifest_path), "gpu_memory_peaks_by_device": gpu_memory_peaks}, indent=2))

if __name__ == "__main__":
    main()
