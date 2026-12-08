"""Focused CPU-only tests for connected-component SAE partitioning."""
import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from centaur_pipeline.data_split import grouped_train_validation_indices


PROMPT_COLUMNS = (
    "full_prefix_prompt",
    "game_local_prompt",
    "game_local_with_instructions_prompt",
)


def metadata_rows(n=8):
    rows = []
    for i in range(n):
        rows.append({
            "participant_group_id": f"g{i}",
            "split": "SAE Training",
            PROMPT_COLUMNS[0]: f"full-{i}",
            PROMPT_COLUMNS[1]: f"local-{i}",
            PROMPT_COLUMNS[2]: f"instructions-{i}",
        })
    return rows


def as_columns(rows):
    return {key: [row[key] for row in rows] for key in rows[0]}


class ConnectedComponentSplitTests(unittest.TestCase):
    def test_transitive_group_and_prompt_edges_stay_in_one_component(self):
        rows = metadata_rows()
        rows[1]["participant_group_id"] = rows[0]["participant_group_id"]
        rows[2][PROMPT_COLUMNS[1]] = rows[1][PROMPT_COLUMNS[1]]
        rows[3][PROMPT_COLUMNS[0]] = rows[2][PROMPT_COLUMNS[0]]
        meta = as_columns(rows)

        train, validation, report = grouped_train_validation_indices(
            meta, validation_fraction=0.25, seed=42, return_report=True
        )
        train2, validation2 = grouped_train_validation_indices(meta, 0.25, 42)
        self.assertEqual(train.tolist(), train2.tolist())
        self.assertEqual(validation.tolist(), validation2.tolist())
        self.assertEqual(report["connected_component_count"], 5)
        self.assertEqual(report["participant_group_overlap_count"], 0)
        self.assertEqual(report["prompt_hash_overlap_by_variant"], {name: 0 for name in PROMPT_COLUMNS})
        self.assertEqual(report["missing_row_count"], 0)
        self.assertEqual(report["multiply_assigned_row_count"], 0)
        self.assertEqual(set(train) | set(validation), set(range(len(rows))))
        self.assertFalse(set(train) & set(validation))

    def test_prompt_metadata_is_required_unless_legacy_mode_is_explicit(self):
        meta = {"participant_group_id": [f"g{i}" for i in range(4)], "split": ["SAE Training"] * 4}
        with self.assertRaisesRegex(ValueError, "requires all three exact prompt variants"):
            grouped_train_validation_indices(meta, 0.25, 42)
        _, _, report = grouped_train_validation_indices(
            meta, 0.25, 42, allow_legacy_participant_only=True, return_report=True
        )
        self.assertEqual(report["split_method"], "legacy_participant_group_only")

    def test_malformed_prompt_metadata_does_not_fall_back_to_legacy(self):
        rows = metadata_rows(4)
        rows[1][PROMPT_COLUMNS[0]] = ""
        with self.assertRaisesRegex(ValueError, "must be nonempty"):
            grouped_train_validation_indices(as_columns(rows), 0.25, 42, allow_legacy_participant_only=True)

    def test_precomputed_hash_columns_are_supported(self):
        rows = []
        for i in range(4):
            row = {"participant_group_id": f"g{i}", "split": "SAE Training"}
            for column in PROMPT_COLUMNS:
                row[f"{column}_sha256"] = hashlib.sha256(f"{column}-{i}".encode()).hexdigest()
            rows.append(row)
        _, _, report = grouped_train_validation_indices(as_columns(rows), 0.25, 42, return_report=True)
        self.assertEqual(report["prompt_hash_source"], "provided_prompt_sha256_columns")
        self.assertTrue(all(count == 0 for count in report["prompt_hash_overlap_by_variant"].values()))

    def test_outer_split_must_remain_sae_training(self):
        rows = metadata_rows(4)
        rows[0]["split"] = "Feature Validation"
        with self.assertRaisesRegex(ValueError, "outer SAE Training split only"):
            grouped_train_validation_indices(as_columns(rows), 0.25, 42)


if __name__ == "__main__":
    unittest.main()
