"""Validation helpers for Role B extraction GPU placement."""
from __future__ import annotations


def parse_gpu_ids(value: str) -> list[int]:
    try:
        ids = [int(part) for part in value.replace(",", " ").split()]
    except ValueError as exc:
        raise ValueError("GPU IDs must be non-negative integers") from exc
    if not ids or any(index < 0 for index in ids):
        raise ValueError("At least one non-negative GPU ID is required")
    if len(set(ids)) != len(ids):
        raise ValueError("GPU IDs must be unique; model pairs cannot overlap")
    return ids


def validate_gpu_configuration(gpu_ids, model_sharding="single", device_count=None):
    ids = parse_gpu_ids(" ".join(str(i) for i in gpu_ids))
    if model_sharding == "single":
        pairs = [(gpu,) for gpu in ids]
    elif model_sharding == "two-gpu":
        if len(ids) not in (2, 4):
            raise ValueError("Two-GPU mode requires two GPUs or two disjoint pairs (four GPUs)")
        pairs = [tuple(ids[i:i + 2]) for i in range(0, len(ids), 2)]
    else:
        raise ValueError("model_sharding must be 'single' or 'two-gpu'")
    if device_count is not None and any(gpu >= device_count for gpu in ids):
        raise ValueError(f"GPU IDs must be below the available device count ({device_count})")
    return pairs
