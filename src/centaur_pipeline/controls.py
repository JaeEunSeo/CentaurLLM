"""Matched feature controls for SAE steering (C-03).

A target feature is compared with the n features whose activation frequency and
max are closest to it. Both statistics are first turned into percentile ranks
among live features, because frequency spans orders of magnitude; distance is
the mean squared difference of the two ranks. Selection is deterministic (ties
broken by feature ID), so no seed is needed.

The 19 matches are deterministic descriptive controls. They are not treated as
exchangeable samples from a null distribution, and comparisons do not produce
inferential p-values.
"""
from __future__ import annotations
import numpy as np
from .provenance import fingerprint

DEFAULT_N_CONTROLS = 19


def validate_frozen_fingerprint(frozen):
    """Reject a missing or stale fingerprint before consuming a frozen file."""
    recorded = frozen.get("frozen_fingerprint")
    payload = {k: v for k, v in frozen.items() if k != "frozen_fingerprint"}
    if not isinstance(recorded, str) or recorded != fingerprint(payload):
        raise ValueError("Frozen feature fingerprint is missing or invalid")
    return recorded


def percentile_rank(values):
    """Rank in [0, 1] (0 = smallest, 1 = largest); tied values share their mean rank."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 1:
        return np.zeros(1)
    order = np.argsort(v, kind="stable")
    ranks = np.empty(n)
    ranks[order] = np.arange(n, dtype=float)
    for value in np.unique(v):                      # average ranks within ties
        tie = v == value
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return ranks / (n - 1)


def parse_id_list(value):
    """Feature IDs from a list, an int, or a comma-separated string (frozen-file format)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [int(x) for x in value.split(",") if x.strip()]
    if isinstance(value, (int, np.integer)):
        return [int(value)]
    return [int(x) for x in value]


def bh_passed_union(frozen):
    """Union over outcomes of `bh_passed_feature_ids` in C's frozen discovery file."""
    by_outcome = frozen.get("bh_passed_feature_ids")
    if by_outcome is None:
        raise ValueError("Frozen file has no bh_passed_feature_ids")
    ids = set()
    for value in by_outcome.values():
        ids.update(parse_id_list(value))
    return sorted(ids)


def select_matched_feature_controls(feature_stats, target_ids, exclude_ids=(), n=DEFAULT_N_CONTROLS):
    """Pick n matched control features for each target.

    `feature_stats` needs per-feature `frequency` and `max` (SAE checkpoint
    `feature_stats`). Candidates are live features (frequency > 0 and max > 0)
    that are not a target and not in `exclude_ids` (Discovery BH-passed
    features). Returns `{"targets": {id: [match, ...]}, "control_sets": [[...], ...]}`:
    control set j holds the j-th closest unused match of every target, in target
    order, so each control run intervenes on as many features as the target run
    and no control feature is reused.
    """
    targets = parse_id_list(target_ids)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Targets must be unique feature IDs")
    if n < 1:
        raise ValueError("Need at least one control per target")
    freq = np.asarray(_as_numpy(feature_stats["frequency"]), dtype=float)
    mx = np.asarray(_as_numpy(feature_stats["max"]), dtype=float)
    if freq.shape != mx.shape or freq.ndim != 1:
        raise ValueError("feature_stats frequency and max must be 1-D and the same length")
    n_features = len(freq)
    if any(t < 0 or t >= n_features for t in targets):
        raise IndexError("Target feature ID is out of bounds")
    live = np.isfinite(freq) & np.isfinite(mx) & (freq > 0) & (mx > 0)
    dead_targets = [t for t in targets if not live[t]]
    if dead_targets:
        raise ValueError(f"Targets {dead_targets} never fired; they cannot be matched")
    live_ids = np.flatnonzero(live)
    freq_rank = np.full(n_features, np.nan)
    max_rank = np.full(n_features, np.nan)
    freq_rank[live_ids] = percentile_rank(freq[live_ids])
    max_rank[live_ids] = percentile_rank(mx[live_ids])
    excluded = set(targets) | set(parse_id_list(exclude_ids))
    candidates = np.array([i for i in live_ids if int(i) not in excluded], dtype=int)

    ranked = {}
    for t in targets:
        mse = ((freq_rank[candidates] - freq_rank[t]) ** 2 + (max_rank[candidates] - max_rank[t]) ** 2) / 2
        # by MSE, then feature ID; rounding makes mathematically equal distances true ties
        order = np.lexsort((candidates, np.round(mse, 12)))
        ranked[t] = [(int(candidates[k]), float(mse[k])) for k in order]

    used, matches = set(), {t: [] for t in targets}
    control_sets = []
    for _ in range(n):
        current = []
        for t in targets:
            pick = next(((fid, m) for fid, m in ranked[t] if fid not in used), None)
            if pick is None:
                raise ValueError(f"Not enough candidate features for {n} controls per target "
                                 f"({len(candidates)} candidates, {len(targets)} targets)")
            fid, m = pick
            used.add(fid)
            current.append(fid)
            matches[t].append({"feature_id": fid, "mse": m,
                               "frequency": float(freq[fid]), "max": float(mx[fid]),
                               "frequency_rank": float(freq_rank[fid]), "max_rank": float(max_rank[fid]),
                               "frequency_diff": float(freq[fid] - freq[t]), "max_diff": float(mx[fid] - mx[t]),
                               "frequency_rank_diff": float(freq_rank[fid] - freq_rank[t]),
                               "max_rank_diff": float(max_rank[fid] - max_rank[t])})
        control_sets.append(current)
    target_info = {str(t): {"frequency": float(freq[t]), "max": float(mx[t]),
                            "frequency_rank": float(freq_rank[t]), "max_rank": float(max_rank[t]),
                            "controls": matches[t]} for t in targets}
    return {"n_controls": n, "n_live_features": int(len(live_ids)), "n_candidates": int(len(candidates)),
            "excluded_feature_ids": sorted(excluded - set(targets)), "targets": target_info,
            "control_sets": control_sets}


def _as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)
