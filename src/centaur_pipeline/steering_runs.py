"""Load evaluate_steering.py outputs (result CSV + .run.json manifest) and group them by role."""
from __future__ import annotations
import csv, json
from collections import defaultdict
from pathlib import Path
from .provenance import fingerprint

CONTROL_ROLES = ("feature_control", "direction_control")


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("inference_status", "ok") == "ok"]


def load_run(path):
    path = Path(path)
    manifest_path = path.with_suffix(path.suffix + ".run.json")
    if not manifest_path.is_file():
        raise ValueError(f"Steering result has no run manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded = manifest.get("fingerprint")
    payload = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if not isinstance(recorded, str) or recorded != fingerprint(payload):
        raise ValueError(f"Steering run manifest fingerprint is missing or invalid: {manifest_path}")
    return {"path": str(path), "manifest": manifest, "rows": read_csv(path)}


def group_runs(runs, split):
    """{strength: {"target": run, "feature_control": {j: run}, "direction_control": {j: run}}}, plus mode and targets.

    All runs must be on `split`, share one target set and one mode, and have no duplicates.
    """
    targets, modes = set(), set()
    by_k = defaultdict(lambda: {"target": None, "feature_control": {}, "direction_control": {}})
    for run in runs:
        m = run["manifest"]
        if m.get("split") != split:
            raise ValueError(f"{run['path']} is not a {split} run")
        role = m.get("run_role", "target")
        targets.add(tuple(m["features"]) if role == "target" else tuple(m.get("control_targets") or ()))
        modes.add(m["mode"])
        slot = by_k[float(m["strength"])]
        if role == "target":
            if slot["target"] is not None:
                raise ValueError(f"Two target runs at strength {m['strength']}")
            slot["target"] = run
        elif role in CONTROL_ROLES:
            idx = int(m["control_index"])
            if idx in slot[role]:
                raise ValueError(f"Duplicate {role} {idx} at strength {m['strength']}")
            slot[role][idx] = run
        else:
            raise ValueError(f"Unexpected run_role {role!r} in {run['path']}")
    if len(targets) != 1 or len(modes) != 1:
        raise ValueError(f"All runs must share one target set and one mode; got targets {targets}, modes {modes}")
    return dict(by_k), modes.pop(), list(targets.pop())
