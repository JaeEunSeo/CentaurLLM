"""Leakage-safe internal SAE train/validation partitioning.

Rows are joined into connected components through shared participant groups or
identical prompt text in any supported prompt variant. Components are assigned
as indivisible units, so neither participant nor exact-prompt leakage can cross
the internal fold boundary.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from collections.abc import Mapping

import numpy as np


DEFAULT_PROMPT_COLUMNS = (
    "full_prefix_prompt",
    "game_local_prompt",
    "game_local_with_instructions_prompt",
)
DEFAULT_PROMPT_HASH_COLUMNS = tuple(f"{name}_sha256" for name in DEFAULT_PROMPT_COLUMNS)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class _DisjointSet:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def _has_column(metadata, column: str) -> bool:
    if isinstance(metadata, Mapping):
        return column in metadata
    return column in metadata


def _column_values(metadata, column: str) -> list[str]:
    if not _has_column(metadata, column):
        raise ValueError(f"Metadata is missing required column {column!r}")
    column_data = metadata[column]
    if hasattr(column_data, "tolist"):
        column_data = column_data.tolist()
    values = ["" if value is None else str(value) for value in column_data]
    if any(not value or value.lower() == "nan" for value in values):
        raise ValueError(f"Metadata column {column!r} must be nonempty for every row")
    return values


def _prompt_hashes(metadata, prompt_columns, prompt_hash_columns):
    """Return three per-row SHA-256 lists, hashing raw text byte-for-byte."""
    has_text = all(column in metadata for column in prompt_columns)
    has_hashes = all(column in metadata for column in prompt_hash_columns)
    if has_text:
        out = []
        for column in prompt_columns:
            values = _column_values(metadata, column)
            out.append([hashlib.sha256(value.encode("utf-8")).hexdigest() for value in values])
        return out, "raw_prompt_text_sha256"
    if has_hashes:
        out = []
        for column in prompt_hash_columns:
            values = _column_values(metadata, column)
            invalid = [i for i, value in enumerate(values) if not _SHA256_RE.fullmatch(value)]
            if invalid:
                raise ValueError(
                    f"Metadata column {column!r} must contain SHA-256 hex digests; "
                    f"invalid row indices include {invalid[:5]}"
                )
            out.append([value.lower() for value in values])
        return out, "provided_prompt_sha256_columns"
    missing_text = [column for column in prompt_columns if column not in metadata]
    missing_hashes = [column for column in prompt_hash_columns if column not in metadata]
    raise ValueError(
        "Leakage-safe SAE split requires all three exact prompt variants or all three "
        "corresponding SHA-256 columns. Missing prompt columns: "
        f"{missing_text}; missing hash columns: {missing_hashes}. "
        "Use allow_legacy_participant_only=True only for an explicit legacy split."
    )


def _closest_component_subset(component_sizes, target_rows, total_rows, seed):
    """Find a seeded, closest-to-target subset sum without splitting components."""
    rng = random.Random(seed)
    component_order = list(range(len(component_sizes)))
    rng.shuffle(component_order)

    # Bitset subset-sum is compact for the dataset sizes used by this pipeline.
    mask = (1 << (total_rows + 1)) - 1
    reachable = [1]
    for index in component_order:
        reachable.append((reachable[-1] | (reachable[-1] << component_sizes[index])) & mask)

    possible = [n for n in range(1, total_rows) if (reachable[-1] >> n) & 1]
    if not possible:
        raise ValueError(
            "Connected-component constraints leave no nonempty train/validation split; "
            "all rows belong to one component. Do not fall back silently to a leaky split."
        )
    min_error = min(abs(n - target_rows) for n in possible)
    best_sums = [n for n in possible if abs(n - target_rows) == min_error]
    remaining = rng.choice(best_sums)

    selected_component_indices = set()
    for step in range(len(component_order), 0, -1):
        index = component_order[step - 1]
        prior = reachable[step - 1]
        # Prefer not taking a component when both paths reach the same sum.
        if (prior >> remaining) & 1:
            continue
        selected_component_indices.add(index)
        remaining -= component_sizes[index]
    if remaining != 0:
        raise RuntimeError("Could not reconstruct the selected connected-component subset")
    return selected_component_indices


def grouped_train_validation_indices(
    metadata,
    validation_fraction=0.1,
    seed=42,
    group_column="participant_group_id",
    *,
    prompt_columns=DEFAULT_PROMPT_COLUMNS,
    prompt_hash_columns=DEFAULT_PROMPT_HASH_COLUMNS,
    allow_legacy_participant_only=False,
    return_report=False,
):
    """Return row indices for a reproducible, leakage-safe internal SAE split.

    Every participant group and every exact prompt string (across all three
    variants) is indivisible. Prompt text is SHA-256 hashed byte-for-byte. A
    metadata table with precomputed hashes may instead provide all three
    ``*_sha256`` columns. Missing prompt metadata raises unless the caller
    explicitly selects ``allow_legacy_participant_only=True``.

    The outer participant split is only validated; this function never changes
    its membership. The default two-index return preserves the existing API.
    Set ``return_report=True`` to receive ``(train_indices, val_indices, report)``.
    """
    if not 0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    if not _has_column(metadata, group_column):
        raise ValueError(f"Metadata is missing {group_column}")
    if _has_column(metadata, "split") and set(_column_values(metadata, "split")) != {"SAE Training"}:
        raise ValueError("Internal SAE validation partition accepts the outer SAE Training split only")

    groups = _column_values(metadata, group_column)
    n_rows = len(groups)
    if n_rows < 2:
        raise ValueError("At least two rows are required for an internal train/validation split")

    prompt_mode = "participant_group_only_legacy"
    prompt_hash_lists = None
    has_all_prompt_columns = all(_has_column(metadata, column) for column in prompt_columns)
    has_all_hash_columns = all(_has_column(metadata, column) for column in prompt_hash_columns)
    if has_all_prompt_columns or has_all_hash_columns:
        # Legacy mode must not suppress malformed or partially empty metadata.
        prompt_hash_lists, prompt_mode = _prompt_hashes(metadata, prompt_columns, prompt_hash_columns)
    elif not allow_legacy_participant_only:
        _prompt_hashes(metadata, prompt_columns, prompt_hash_columns)  # raises a descriptive error

    dsu = _DisjointSet(n_rows)
    first_row_by_group = {}
    for index, group in enumerate(groups):
        if group in first_row_by_group:
            dsu.union(index, first_row_by_group[group])
        else:
            first_row_by_group[group] = index

    if prompt_hash_lists is not None:
        first_row_by_prompt_hash = {}
        for variant_hashes in prompt_hash_lists:
            for index, prompt_hash in enumerate(variant_hashes):
                if prompt_hash in first_row_by_prompt_hash:
                    dsu.union(index, first_row_by_prompt_hash[prompt_hash])
                else:
                    first_row_by_prompt_hash[prompt_hash] = index

    component_rows = {}
    for index in range(n_rows):
        component_rows.setdefault(dsu.find(index), []).append(index)
    components = list(component_rows.values())
    component_sizes = [len(rows) for rows in components]
    if len(components) < 2:
        raise ValueError(
            "Connected-component constraints leave no nonempty train/validation split; "
            "all rows belong to one component. Do not fall back silently to a leaky split."
        )

    target_validation_rows = max(1, min(n_rows - 1, round(n_rows * validation_fraction)))
    validation_component_indices = _closest_component_subset(
        component_sizes, target_validation_rows, n_rows, seed
    )
    validation_rows = [
        row for component_index in validation_component_indices for row in components[component_index]
    ]
    train_rows = [
        row for component_index, rows in enumerate(components)
        if component_index not in validation_component_indices for row in rows
    ]
    train = np.asarray(sorted(train_rows), dtype=int)
    validation = np.asarray(sorted(validation_rows), dtype=int)

    # Defensive postconditions: complete one-time assignment and no shared group.
    assigned = np.concatenate((train, validation))
    if len(assigned) != n_rows or len(np.unique(assigned)) != n_rows or set(assigned.tolist()) != set(range(n_rows)):
        raise RuntimeError("Internal split contains missing or multiply assigned context rows")
    train_groups, validation_groups = {groups[i] for i in train}, {groups[i] for i in validation}
    if train_groups & validation_groups:
        raise RuntimeError("Participant-group leakage in internal SAE split")

    prompt_overlap_by_variant = {}
    if prompt_hash_lists is not None:
        for column, hashes in zip(prompt_columns, prompt_hash_lists):
            train_hashes = {hashes[i] for i in train}
            validation_hashes = {hashes[i] for i in validation}
            overlap_count = len(train_hashes & validation_hashes)
            prompt_overlap_by_variant[column] = overlap_count
            if overlap_count:
                raise RuntimeError(f"Exact prompt leakage in {column}: {overlap_count} shared hashes")

    actual_fraction = len(validation) / n_rows
    sorted_sizes = sorted(component_sizes)
    report = {
        "split_method": "connected_components_participant_and_exact_prompt_hashes" if prompt_hash_lists is not None else "legacy_participant_group_only",
        "prompt_hash_source": prompt_mode,
        "prompt_variant_columns": list(prompt_columns) if prompt_hash_lists is not None else [],
        "n_rows": n_rows,
        "connected_component_count": len(components),
        "component_size_distribution": {
            "min": min(component_sizes),
            "median": float(np.median(sorted_sizes)),
            "p90": float(np.percentile(sorted_sizes, 90)),
            "max": max(component_sizes),
            "size_frequency": {str(size): count for size, count in sorted(Counter(component_sizes).items())},
        },
        "validation_fraction_requested": float(validation_fraction),
        "validation_fraction_actual": actual_fraction,
        "validation_fraction_difference": actual_fraction - float(validation_fraction),
        "validation_fraction_absolute_error": abs(actual_fraction - float(validation_fraction)),
        "target_validation_rows_rounded": target_validation_rows,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_participant_group_count": len(train_groups),
        "validation_participant_group_count": len(validation_groups),
        "participant_group_overlap_count": len(train_groups & validation_groups),
        "prompt_hash_overlap_by_variant": prompt_overlap_by_variant,
        "assigned_row_count": len(assigned),
        "missing_row_count": n_rows - len(np.unique(assigned)),
        "multiply_assigned_row_count": len(assigned) - len(np.unique(assigned)),
        "seed": int(seed),
    }
    return (train, validation, report) if return_report else (train, validation)
