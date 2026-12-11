#!/usr/bin/env python3
"""Confirmatory exploration analysis on Final Steering Evaluation (C-03, C-05, C-06).

Inputs: the Final baseline CSV, and the steering CSVs (with `.run.json`) of one target at
its frozen strength: the target run, 19 matched feature controls, 19 random-direction
controls. For the chosen outcome it reports

- baseline exploration signal: outcome probability at horizon 6 minus horizon 1
- steering effect: (steered - baseline) change at horizon 6 minus at horizon 1, with a
  participant-cluster bootstrap CI (seed 42, 2,000 resamples)
- the target's signed effect relative to each control effect distribution, with an
  average-tie descriptive rank and the number of controls it outperformed. Controls
  are deterministic matches, not exchangeable null samples, so no p-value is computed.
- rows and participant-group counts actually analysed (reported as a limitation when small)

directed = Unequal Information ([1,3]) rows, P(less-seen arm);
random = Equal Information ([2,2]) rows, P(lower observed-mean arm).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from centaur_pipeline.behavior import (OUTCOME_SPECS, bootstrap_horizon_contrast, describe_control_comparison,
                                       horizon_contrast, paired_outcome_deltas, signed_effect,
                                       vocabulary_mass_ratio, _float)
from centaur_pipeline.provenance import file_sha256, fingerprint
from centaur_pipeline.steering_runs import CONTROL_ROLES, group_runs, load_run, read_csv

FINAL_SPLIT = "Final Steering Evaluation"


def outcome_levels(rows, outcome):
    """(participant group, horizon, outcome probability) for one run's rows of the outcome's condition."""
    spec = OUTCOME_SPECS[outcome]
    out = []
    for r in rows:
        if r.get("information_condition") != spec["condition"]:
            continue
        v = _float(r.get(spec["probability"]))
        if v is None:
            raise ValueError(f"Missing {spec['probability']} for {r['unique_prompt_id']}")
        out.append((str(r.get("participant_group_id")), str(int(float(r["horizon"]))), v))
    return out


def analyze(baseline_rows, runs, outcome, expected_direction, n_boot=2000, seed=42, n_controls=19):
    if outcome not in OUTCOME_SPECS:
        raise ValueError(f"outcome must be one of {sorted(OUTCOME_SPECS)}")
    if any(r.get("split") != FINAL_SPLIT for r in baseline_rows):
        raise ValueError(f"Baseline must contain only {FINAL_SPLIT} rows")
    by_k, mode, targets = group_runs(runs, FINAL_SPLIT)
    if len(by_k) != 1:
        raise ValueError(f"Final analysis takes one frozen strength; got {sorted(by_k)}")
    (k, slot), = by_k.items()
    if slot["target"] is None:
        raise ValueError("No target run")
    target_rows = slot["target"]["rows"]
    deltas = paired_outcome_deltas(baseline_rows, target_rows, outcome)
    effect = bootstrap_horizon_contrast(deltas, n_boot, seed)
    signed = signed_effect(effect["effect"], expected_direction, mode)
    report = {"outcome": outcome, "condition": OUTCOME_SPECS[outcome]["condition"], "mode": mode, "strength": k,
              "target_feature_ids": targets, "expected_direction": expected_direction,
              "baseline_exploration": bootstrap_horizon_contrast(outcome_levels(baseline_rows, outcome), n_boot, seed),
              "steering_effect": {**effect, "signed_effect": signed},
              "vocabulary_mass": vocabulary_mass_ratio(baseline_rows, target_rows),
              "n_rows_analysed": len(deltas), "n_participant_groups": effect["n_participant_groups"],
              "bootstrap": {"n_boot": n_boot, "seed": seed, "unit": "participant_group_id"}}
    for role in CONTROL_ROLES:
        got = slot[role]
        if sorted(got) != list(range(n_controls)):
            report[role] = {"status": f"incomplete: have {sorted(got)}, need 0..{n_controls - 1}"}
            continue
        effects = [signed_effect(horizon_contrast(paired_outcome_deltas(baseline_rows, got[j]["rows"], outcome))["effect"],
                                 expected_direction, mode) for j in range(n_controls)]
        report[role] = {"status": "complete", **describe_control_comparison(signed, effects), "signed_effects": effects}
    # This is a prespecified descriptive criterion, not a control-based significance test.
    factor = signed_effect(1.0, expected_direction, mode)
    signed_ci = sorted(factor * v for v in (effect["ci_low"], effect["ci_high"])) if effect["ci_low"] is not None else None
    report["steering_effect"]["signed_ci"] = signed_ci
    report["descriptive_criteria_met"] = bool(signed_ci and signed_ci[0] > 0
        and all(report[r].get("n_controls_outperformed") == n_controls for r in CONTROL_ROLES))
    report["limitations"] = [f"{effect['n_participant_groups']} participant groups: cluster bootstrap CI may be too narrow "
                             "when groups are few; interpret as descriptive, not definitive",
                             "Wilson transcripts are in Minitaur's training data; Final is held out from feature "
                             "discovery and strength selection only"]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", required=True, type=Path, help="Final Steering Evaluation baseline CSV")
    p.add_argument("--runs", required=True, nargs="+", type=Path, help="target + control steering CSVs at the frozen strength")
    p.add_argument("--outcome", required=True, choices=sorted(OUTCOME_SPECS))
    p.add_argument("--expected-direction", required=True, type=int, choices=[1, -1],
                   help="sign of the target's horizon-6 correlation (frozen file expected_direction)")
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit(f"Report already exists; refusing to overwrite: {a.output}")
    report = analyze(read_csv(a.baseline), [load_run(r) for r in a.runs], a.outcome, a.expected_direction,
                     a.n_bootstrap, a.seed)
    report["inputs"] = {"baseline_sha256": file_sha256(a.baseline), "runs": {str(r): file_sha256(r) for r in a.runs}}
    report["report_fingerprint"] = fingerprint(report)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    e = report["steering_effect"]
    print(json.dumps({"outcome": a.outcome, "effect": e["effect"], "ci": [e["ci_low"], e["ci_high"]],
                      "descriptive_criteria_met": report["descriptive_criteria_met"]}))


if __name__ == "__main__":
    main()
