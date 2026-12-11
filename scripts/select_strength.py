#!/usr/bin/env python3
"""Pick the steering strength on Feature Validation (C-02) and write the decision once.

Inputs are `evaluate_steering.py` result CSVs (each with its `.run.json` manifest) for one
target and one mode at several strengths k: the target run plus its 19 matched feature
controls (`--controls`) and 19 random-direction controls (`--direction-control-index`).

For each k > 0 the rule is:
  1. output kept: mean choice-token mass of the target run >= --min-mass-ratio (0.90) of baseline
  2. the target's signed exploration effect beats all 19 feature controls
  3. ... and all 19 random-direction controls
The selected strength is the smallest k meeting all three. If none does, none is selected.
Exploration effect = change at horizon 6 minus change at horizon 1 (C-06), signed so that
positive is the hypothesised direction.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from centaur_pipeline.behavior import (OUTCOME_SPECS, describe_control_comparison, horizon_contrast,
                                       paired_outcome_deltas, signed_effect, vocabulary_mass_ratio)
from centaur_pipeline.provenance import file_sha256, fingerprint
from centaur_pipeline.steering_runs import group_runs, load_run, read_csv
from centaur_pipeline.controls import validate_frozen_fingerprint

VALIDATION_SPLIT = "Feature Validation"
N_CONTROLS = 19


def validate_validation_baseline_manifest(path, contexts_sha256):
    manifest_path = Path(path).with_suffix(Path(path).suffix + ".manifest.json")
    if not manifest_path.is_file():
        raise ValueError("Feature Validation baseline manifest is required to freeze Final settings")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest.get("config")
    if not isinstance(config, dict) or manifest.get("config_fingerprint") != fingerprint(config):
        raise ValueError("Feature Validation baseline config fingerprint is invalid")
    signed = {key: manifest.get(key) for key in ("schema_version", "config", "config_fingerprint",
        "input_fingerprints", "git_commit", "synthetic_mode")}
    if manifest.get("manifest_fingerprint") != fingerprint(signed):
        raise ValueError("Feature Validation baseline manifest fingerprint is invalid")
    if config.get("split_filter") != VALIDATION_SPLIT:
        raise ValueError("Strength decision baseline must be filtered to Feature Validation")
    if manifest.get("input_fingerprints", {}).get("contexts_csv_sha256") != contexts_sha256:
        raise ValueError("Feature Validation baseline dataset fingerprint does not match contexts")
    split_ids_fingerprint = manifest.get("input_fingerprints", {}).get("filtered_ids_and_split_sha256")
    if not isinstance(split_ids_fingerprint, str) or not split_ids_fingerprint:
        raise ValueError("Feature Validation baseline has no filtered-ID/split provenance fingerprint")
    return manifest


def build_frozen_configuration(report, runs, frozen, frozen_sha256, contexts_sha256,
                               baseline_sha256, baseline_manifest):
    """Capture only the selected, fully validated Feature Validation invocation."""
    selected = report.get("selected_strength")
    if selected is None:
        return None
    by_k, _, _ = group_runs(runs, VALIDATION_SPLIT)
    slot = by_k.get(float(selected))
    if not slot or slot.get("target") is None:
        raise ValueError("Selected Feature Validation strength has no target run")
    target_manifest = slot["target"]["manifest"]
    inputs = target_manifest.get("input_fingerprints") or {}
    if target_manifest.get("split") != VALIDATION_SPLIT:
        raise ValueError("Selected target run is not Feature Validation")
    if inputs.get("contexts_csv_sha256") != contexts_sha256:
        raise ValueError("Selected target context fingerprint differs from the validation dataset")
    if inputs.get("baseline_csv_sha256") != baseline_sha256:
        raise ValueError("Selected target baseline hash differs from the selection baseline")
    if target_manifest.get("frozen_sha256") != frozen_sha256 or target_manifest.get("frozen_fingerprint") != frozen.get("frozen_fingerprint"):
        raise ValueError("Selected target run did not use this frozen discovery file")
    expected_direction_map = target_manifest.get("expected_direction") or {}
    directions = {int(v) for v in expected_direction_map.values()}
    if len(directions) != 1:
        raise ValueError("Selected target features do not share one frozen expected direction")
    role_runs = [slot["target"]]
    for role in ("feature_control", "direction_control"):
        got = slot[role]
        if sorted(got) != list(range(N_CONTROLS)):
            raise ValueError(f"Cannot freeze settings with incomplete {role} runs")
        role_runs.extend(got[j] for j in range(N_CONTROLS))
    common = ("mode", "strength_reference", "clamp_value", "layer", "token_position", "prompt_variant",
              "model_id", "model_revision", "dtype", "device", "model_sharding", "prefill_mode", "prefill_chunk_size")
    for run in role_runs:
        m = run["manifest"]
        if m.get("split") != VALIDATION_SPLIT or m.get("input_fingerprints", {}).get("contexts_csv_sha256") != contexts_sha256:
            raise ValueError("Validation control run has a split or dataset provenance mismatch")
        if m.get("input_fingerprints", {}).get("baseline_csv_sha256") != baseline_sha256:
            raise ValueError("Validation run set mixes baseline files")
        if m.get("input_fingerprints", {}).get("sae_checkpoint_sha256") != inputs.get("sae_checkpoint_sha256"):
            raise ValueError("Validation run set mixes SAE checkpoints")
        if m.get("frozen_sha256") != frozen_sha256 or m.get("frozen_fingerprint") != frozen.get("frozen_fingerprint"):
            raise ValueError("Validation run set mixes frozen discovery provenance")
        if any(m.get(k) != target_manifest.get(k) for k in common):
            raise ValueError("Validation run set mixes execution settings")
    control_fingerprints = sorted({slot["feature_control"][j]["manifest"].get("controls_fingerprint")
                                   for j in range(N_CONTROLS)})
    if len(control_fingerprints) != 1 or not control_fingerprints[0]:
        raise ValueError("Matched controls do not share one verified controls-file fingerprint")
    selected_level = next((lv for lv in report["levels"] if float(lv["strength"]) == float(selected)), None)
    if not selected_level or not selected_level.get("passed"):
        raise ValueError("Selected strength has no passing Feature Validation decision")
    cfg = {k: target_manifest.get(k) for k in common}
    cfg.update({"validation_split": VALIDATION_SPLIT, "target_feature_ids": list(report["target_feature_ids"]),
        "outcome": report["outcome"], "expected_direction": next(iter(directions)),
        "selected_strength": float(selected), "contexts_csv_sha256": contexts_sha256,
        "validation_baseline_sha256": baseline_sha256,
        "validation_baseline_manifest_fingerprint": baseline_manifest["manifest_fingerprint"],
        "validation_split_ids_fingerprint": baseline_manifest.get("input_fingerprints", {}).get("filtered_ids_and_split_sha256"),
        "sae_checkpoint_sha256": inputs.get("sae_checkpoint_sha256"),
        "frozen_file_sha256": frozen_sha256, "frozen_fingerprint": frozen.get("frozen_fingerprint"),
        "control_fingerprints": control_fingerprints,
        "direction_control_seeds": sorted(slot["direction_control"][j]["manifest"].get("direction_seed")
                                           for j in range(N_CONTROLS)),
        "validation_run_manifest_fingerprints": [r["manifest"].get("fingerprint") for r in role_runs]})
    if any(not x for x in cfg["validation_run_manifest_fingerprints"]):
        raise ValueError("Feature Validation run set has a missing manifest fingerprint")
    return cfg


def expected_direction_from_frozen(frozen, outcome, targets):
    signs = {int(f["feature_id"]): int(f["expected_direction"]) for f in frozen.get("features", []) if f.get("outcome") == outcome}
    missing = [t for t in targets if t not in signs]
    if missing:
        raise ValueError(f"Targets {missing} are not validated {outcome} features in the frozen file")
    values = {signs[t] for t in targets}
    if len(values) != 1:
        raise ValueError("Targets steered together must share one expected direction; steer them separately")
    return values.pop()


def select_strength(baseline_rows, runs, outcome, expected_direction, min_mass_ratio=0.90, n_controls=N_CONTROLS):
    if outcome not in OUTCOME_SPECS:
        raise ValueError(f"outcome must be one of {sorted(OUTCOME_SPECS)}")
    try:
        by_k, mode, target_ids = group_runs(runs, VALIDATION_SPLIT)
    except ValueError as exc:
        if "is not a" in str(exc):
            raise ValueError(f"{exc}; strength is never chosen on Final") from None
        raise

    def effect(run):
        deltas = paired_outcome_deltas(baseline_rows, run["rows"], outcome)
        c = horizon_contrast(deltas)
        return {**c, "signed_effect": signed_effect(c["effect"], expected_direction, mode)}

    levels = []
    for k in sorted(by_k):
        if k <= 0:
            continue
        slot = by_k[k]
        level = {"strength": k, "passed": False}
        if slot["target"] is None:
            level["status"] = "missing target run"
            levels.append(level); continue
        level["target"] = effect(slot["target"])
        level["vocabulary_mass"] = vocabulary_mass_ratio(baseline_rows, slot["target"]["rows"])
        level["output_kept"] = level["vocabulary_mass"]["ratio"] >= min_mass_ratio
        complete = True
        for role in ("feature_control", "direction_control"):
            got = slot[role]
            if sorted(got) != list(range(n_controls)):
                level[role] = {"status": f"incomplete: have {sorted(got)}, need 0..{n_controls - 1}"}
                complete = False; continue
            effects = [effect(got[i])["signed_effect"] for i in range(n_controls)]
            level[role] = {**describe_control_comparison(level["target"]["signed_effect"], effects), "signed_effects": effects}
        level["status"] = "complete" if complete else "incomplete controls"
        level["passed"] = bool(complete and level["output_kept"]
                               and level["feature_control"]["n_controls_outperformed"] == n_controls
                               and level["direction_control"]["n_controls_outperformed"] == n_controls)
        levels.append(level)
    chosen = next((lv["strength"] for lv in levels if lv["passed"]), None)
    return {"outcome": outcome, "mode": mode, "target_feature_ids": target_ids,
            "expected_direction": expected_direction, "min_mass_ratio": min_mass_ratio, "n_controls": n_controls,
            "rule": "smallest k > 0 with mass ratio >= min and signed effect descriptively above all feature and direction controls; controls are not treated as exchangeable null samples",
            "effect_definition": "mean change at horizon 6 minus at horizon 1 in the outcome probability; "
                                 "signed by expected_direction x intervention direction",
            "levels": levels, "selected_strength": chosen}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", required=True, type=Path, help="Feature Validation baseline result CSV")
    p.add_argument("--runs", required=True, nargs="+", type=Path, help="steering result CSVs (target and control runs)")
    p.add_argument("--outcome", required=True, choices=sorted(OUTCOME_SPECS))
    direction = p.add_mutually_exclusive_group(required=True)
    direction.add_argument("--frozen", type=Path, help="C's frozen file; expected_direction is read for the targets")
    direction.add_argument("--expected-direction", type=int, choices=[1, -1])
    p.add_argument("--min-mass-ratio", type=float, default=0.90)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit(f"Strength decision already exists; refusing to overwrite: {a.output}")
    baseline = read_csv(a.baseline)
    if any(r.get("split") != VALIDATION_SPLIT for r in baseline):
        raise ValueError(f"Baseline must contain only {VALIDATION_SPLIT} rows")
    runs = [load_run(r) for r in a.runs]
    frozen = None
    if a.frozen:
        frozen = json.loads(a.frozen.read_text(encoding="utf-8"))
        validate_frozen_fingerprint(frozen)
        targets = [m for r in runs if r["manifest"].get("run_role", "target") == "target" for m in r["manifest"]["features"]]
        direction_value = expected_direction_from_frozen(frozen, a.outcome, sorted(set(targets)))
    else:
        direction_value = a.expected_direction
    report = select_strength(baseline, runs, a.outcome, direction_value, a.min_mass_ratio)
    contexts_sha256 = None
    baseline_manifest = None
    frozen_sha256 = file_sha256(a.frozen) if a.frozen else None
    if frozen is not None:
        context_values = {r["manifest"].get("input_fingerprints", {}).get("contexts_csv_sha256") for r in runs}
        if len(context_values) != 1 or not next(iter(context_values)):
            raise ValueError("Feature Validation runs must share one contexts dataset fingerprint")
        contexts_sha256 = next(iter(context_values))
        baseline_manifest = validate_validation_baseline_manifest(a.baseline, contexts_sha256)
        report["frozen_configuration"] = build_frozen_configuration(report, runs, frozen, frozen_sha256,
            contexts_sha256, file_sha256(a.baseline), baseline_manifest)
        report["selected_level_passed"] = report["frozen_configuration"] is not None
    else:
        report["frozen_configuration"] = None
        report["selected_level_passed"] = False
    report["inputs"] = {"baseline_sha256": file_sha256(a.baseline),
                        "runs": {str(r): file_sha256(r) for r in a.runs},
                        "frozen_sha256": frozen_sha256}
    report["decision_fingerprint"] = fingerprint(report)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_strength": report["selected_strength"],
                      "levels": [{"k": lv["strength"], "passed": lv["passed"], "status": lv["status"]} for lv in report["levels"]]}))


if __name__ == "__main__":
    main()
