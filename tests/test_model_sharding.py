"""Unit tests for explicit two-GPU Minitaur placement."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "artifacts" / "minitaur_baseline")
)

from model_sharding import (
    build_two_gpu_device_map,
    reset_gpu_memory_stats,
    gpu_memory_report,
    validate_two_gpu_environment,
)

import torch


class TestModelSharding(unittest.TestCase):

    def test_minitaur_32_layer_distribution(self):
        device_map = build_two_gpu_device_map(32)

        for i in range(16):
            self.assertEqual(
                device_map[f"model.layers.{i}"], 0
            )

        for i in range(16, 32):
            self.assertEqual(
                device_map[f"model.layers.{i}"], 1
            )

    def test_embedding_and_output_placement(self):
        device_map = build_two_gpu_device_map(32)

        self.assertEqual(device_map["model.embed_tokens"], 0)
        self.assertEqual(device_map["model.rotary_emb"], 0)
        self.assertEqual(device_map["model.norm"], 1)
        self.assertEqual(device_map["lm_head"], 1)

    def test_odd_number_of_layers(self):
        device_map = build_two_gpu_device_map(5)

        expected = [0, 0, 1, 1, 1]

        for i, gpu in enumerate(expected):
            self.assertEqual(
                device_map[f"model.layers.{i}"], gpu
            )

    def test_invalid_layer_count(self):
        for count in [-1, 0, 1]:
            with self.assertRaises(ValueError):
                build_two_gpu_device_map(count)

    def test_no_cpu_or_disk_offload(self):
        device_map = build_two_gpu_device_map(32)

        self.assertEqual(set(device_map.values()), {0, 1})

    @patch("torch.cuda.is_available", return_value=False)
    def test_cuda_unavailable(self, mock_available):
        with self.assertRaises(RuntimeError):
            validate_two_gpu_environment(torch.bfloat16)

    @patch("torch.cuda.device_count", return_value=1)
    @patch("torch.cuda.is_available", return_value=True)
    def test_insufficient_gpu_count(
        self, mock_available, mock_count
    ):
        with self.assertRaises(RuntimeError):
            validate_two_gpu_environment(torch.bfloat16)

    @patch("torch.cuda.reset_peak_memory_stats")
    def test_reset_memory_on_both_gpus(self, mock_reset):
        reset_gpu_memory_stats([0, 1])

        self.assertEqual(
            [call.args for call in mock_reset.call_args_list],
            [(0,), (1,)]
        )

    @patch("torch.cuda.max_memory_reserved")
    @patch("torch.cuda.max_memory_allocated")
    def test_per_gpu_memory_report(
        self, mock_allocated, mock_reserved
    ):
        mock_allocated.side_effect = [100, 200]
        mock_reserved.side_effect = [150, 250]

        report = gpu_memory_report([0, 1])

        self.assertEqual(
            report,
            {
                "cuda:0": {
                    "peak_allocated_bytes": 100,
                    "peak_reserved_bytes": 150,
                },
                "cuda:1": {
                    "peak_allocated_bytes": 200,
                    "peak_reserved_bytes": 250,
                },
            },
        )

    def test_empty_gpu_memory_report(self):
        self.assertEqual(gpu_memory_report([]), {})


if __name__ == "__main__":
    unittest.main()
