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
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from centaur_pipeline.behavior import (OUTCOME_SPECS, control_rank_test, horizon_contrast,
                                       paired_outcome_deltas, signed_effect, vocabulary_mass_ratio)
from centaur_pipeline.provenance import file_sha256, fingerprint

VALIDATION_SPLIT = "Feature Validation"
N_CONTROLS = 19


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("inference_status", "ok") == "ok"]


def load_run(path):
    path = Path(path)
    manifest_path = path.with_suffix(path.suffix + ".run.json")
    if not manifest_path.is_file():
        raise ValueError(f"Steering result has no run manifest: {manifest_path}")
    return {"path": str(path), "manifest": json.loads(manifest_path.read_text(encoding="utf-8")), "rows": read_csv(path)}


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
    targets, modes = set(), set()
    by_k = defaultdict(lambda: {"target": None, "feature_control": {}, "direction_control": {}})
    for run in runs:
        m = run["manifest"]
        if m.get("split") != VALIDATION_SPLIT:
            raise ValueError(f"{run['path']} is not a {VALIDATION_SPLIT} run; strength is never chosen on Final")
        role = m.get("run_role", "target")
        tset = tuple(m["features"]) if role == "target" else tuple(m.get("control_targets") or ())
        targets.add(tset); modes.add(m["mode"])
        slot = by_k[float(m["strength"])]
        if role == "target":
            if slot["target"] is not None:
                raise ValueError(f"Two target runs at strength {m['strength']}")
            slot["target"] = run
        elif role in ("feature_control", "direction_control"):
            idx = int(m["control_index"])
            if idx in slot[role]:
                raise ValueError(f"Duplicate {role} {idx} at strength {m['strength']}")
            slot[role][idx] = run
        else:
            raise ValueError(f"Unexpected run_role {role!r} in {run['path']}")
    if len(targets) != 1 or len(modes) != 1:
        raise ValueError(f"All runs must share one target set and one mode; got targets {targets}, modes {modes}")
    mode = modes.pop()
    target_ids = list(targets.pop())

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
            level[role] = {**control_rank_test(level["target"]["signed_effect"], effects), "signed_effects": effects}
        level["status"] = "complete" if complete else "incomplete controls"
        level["passed"] = bool(complete and level["output_kept"]
                               and level["feature_control"]["beats_all"] and level["direction_control"]["beats_all"])
        levels.append(level)
    chosen = next((lv["strength"] for lv in levels if lv["passed"]), None)
    return {"outcome": outcome, "mode": mode, "target_feature_ids": target_ids,
            "expected_direction": expected_direction, "min_mass_ratio": min_mass_ratio, "n_controls": n_controls,
            "rule": "smallest k > 0 with mass ratio >= min and signed effect above all feature and direction controls",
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
    if a.frozen:
        targets = [m for r in runs if r["manifest"].get("run_role", "target") == "target" for m in r["manifest"]["features"]]
        direction_value = expected_direction_from_frozen(json.loads(a.frozen.read_text(encoding="utf-8")), a.outcome, sorted(set(targets)))
    else:
        direction_value = a.expected_direction
    report = select_strength(baseline, runs, a.outcome, direction_value, a.min_mass_ratio)
    report["inputs"] = {"baseline_sha256": file_sha256(a.baseline),
                        "runs": {str(r): file_sha256(r) for r in a.runs},
                        "frozen_sha256": file_sha256(a.frozen) if a.frozen else None}
    report["decision_fingerprint"] = fingerprint(report)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_strength": report["selected_strength"],
                      "levels": [{"k": lv["strength"], "passed": lv["passed"], "status": lv["status"]} for lv in report["levels"]]}))


if __name__ == "__main__":
    main()
