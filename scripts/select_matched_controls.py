#!/usr/bin/env python3
"""Choose matched control features for steering targets (C-03) and write them once.

Reads `feature_stats` (frequency, max) from the SAE checkpoint and, if given, C's
frozen discovery file to exclude every Discovery BH-passed feature. The output
JSON is passed to `evaluate_steering.py --controls ... --control-index j`.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from centaur_pipeline.controls import (DEFAULT_N_CONTROLS, bh_passed_union, parse_id_list,
                                       select_matched_feature_controls, validate_frozen_fingerprint)
from centaur_pipeline.provenance import file_sha256, fingerprint


def build_controls(checkpoint, checkpoint_sha256, targets, frozen=None, frozen_sha256=None, extra_exclude=(),
                   n=DEFAULT_N_CONTROLS):
    stats = checkpoint.get("feature_stats")
    if not stats or "frequency" not in stats or "max" not in stats:
        raise ValueError("SAE checkpoint has no feature_stats frequency/max; retrain with the current scripts/train_sae.py")
    exclude = set(parse_id_list(extra_exclude))
    if frozen is not None:
        validate_frozen_fingerprint(frozen)
        exclude.update(bh_passed_union(frozen))
        frozen_ids = set()
        for value in frozen.get("feature_ids_by_outcome", {}).values():
            frozen_ids.update(parse_id_list(value))
        missing = [t for t in targets if t not in frozen_ids]
        if missing:
            raise ValueError(f"Targets {missing} are not validated features in the frozen file")
    result = select_matched_feature_controls(stats, targets, sorted(exclude), n)
    record = {"schema_version": 1, "target_feature_ids": list(targets),
              "sae_checkpoint_sha256": checkpoint_sha256,
              "feature_stats_split": stats.get("split"), "feature_stats_rows": _int_or_none(stats.get("rows")),
              "frozen_file_sha256": frozen_sha256,
              "rule": "nearest by mean squared difference of percentile ranks (frequency, max) among live features; "
                      "excludes targets, dead features and Discovery BH-passed features; ties by feature ID",
              **result}
    record["controls_fingerprint"] = fingerprint(record)
    return record


def _int_or_none(value):
    if value is None:
        return None
    return int(value.item() if hasattr(value, "item") else value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--features", required=True, help="comma-separated target feature IDs (one steering run)")
    p.add_argument("--frozen", type=Path, help="C's frozen discovery JSON; its bh_passed_feature_ids are excluded")
    p.add_argument("--exclude", default="", help="extra comma-separated feature IDs to exclude")
    p.add_argument("--n", type=int, default=DEFAULT_N_CONTROLS)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit(f"Controls file already exists; refusing to overwrite: {a.output}")
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    frozen = json.loads(a.frozen.read_text(encoding="utf-8")) if a.frozen else None
    record = build_controls(ckpt, file_sha256(a.checkpoint), parse_id_list(a.features), frozen,
                            file_sha256(a.frozen) if a.frozen else None, a.exclude, a.n)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"targets": record["target_feature_ids"], "n_candidates": record["n_candidates"],
                      "control_sets": len(record["control_sets"])}))


if __name__ == "__main__":
    main()
