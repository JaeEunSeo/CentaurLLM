"""Explicit two-GPU layer placement for Llama-based Minitaur."""

from __future__ import annotations

import torch


def build_two_gpu_device_map(num_hidden_layers: int) -> dict:
    """Split transformer layers across two visible CUDA devices."""

    if num_hidden_layers < 2:
        raise ValueError("At least two transformer layers are required.")

    midpoint = num_hidden_layers // 2

    device_map = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 1,
        "lm_head": 1,
    }

    for layer_idx in range(num_hidden_layers):
        device_map[f"model.layers.{layer_idx}"] = (
            0 if layer_idx < midpoint else 1
        )

    return device_map


def validate_two_gpu_environment(dtype) -> None:
    """Fail early if two suitable CUDA devices are unavailable."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if torch.cuda.device_count() != 2:
        raise RuntimeError(
            "Two-GPU mode requires exactly two visible CUDA devices. "
            "Set CUDA_VISIBLE_DEVICES explicitly."
        )

    for index in range(2):
        with torch.cuda.device(index):
            if (
                dtype == torch.bfloat16
                and not torch.cuda.is_bf16_supported()
            ):
                raise RuntimeError(
                    f"CUDA device {index} does not support BF16."
                )


def model_input_device(model):
    """Return the device hosting the input embeddings."""

    return model.get_input_embeddings().weight.device


def model_output_device(model):
    """Return the device hosting the vocabulary projection."""

    return model.get_output_embeddings().weight.device


def reset_gpu_memory_stats(device_indices):
    """Reset peak memory counters on selected GPUs."""

    for index in device_indices:
        torch.cuda.reset_peak_memory_stats(index)


def gpu_memory_report(device_indices):
    """Collect per-device peak CUDA memory statistics."""

    report = {}

    for index in device_indices:
        report[f"cuda:{index}"] = {
            "peak_allocated_bytes": int(
                torch.cuda.max_memory_allocated(index)
            ),
            "peak_reserved_bytes": int(
                torch.cuda.max_memory_reserved(index)
            ),
        }

    return report
