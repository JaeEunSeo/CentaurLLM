"""Compare paired Minitaur baseline inference runs."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


KEY_FIELDS = (
    "unique_prompt_id",
    "prompt_variant",
)

EXACT_FIELDS = (
    "prompt_token_length",
    "arm_a_continuation_token_ids",
    "arm_b_continuation_token_ids",
    "choice_branch_token_index",
    "choice_branch_arm_a_token_id",
    "choice_branch_arm_b_token_id",
    "boundary_status",
    "model_id",
    "model_revision",
    "dtype",
    "attention_implementation",
    "dataset_fingerprint",
    "split_fingerprint",
    "human_choice",
    "arm_a_original_label",
    "arm_b_original_label",
)

NUMERIC_FIELDS = (
    "arm_a_branch_probability_restricted",
    "arm_b_branch_probability_restricted",
    "arm_a_sequence_choice_probability",
    "arm_b_sequence_choice_probability",
    "arm_a_sequence_logprob",
    "arm_b_sequence_logprob",
    "human_choice_branch_nll",
    "human_choice_sequence_nll",
    "choice_branch_vocabulary_mass",
)


def load_results(path):
    rows = {}

    with Path(path).open(
        encoding="utf-8", newline=""
    ) as f:

        for row in csv.DictReader(f):
            key = tuple(row[k] for k in KEY_FIELDS)

            if key in rows:
                raise ValueError(
                    f"Duplicate context/variant: {key}"
                )

            if row["inference_status"] != "ok":
                raise ValueError(
                    f"Failed inference: {key}"
                )

            if row["boundary_status"] != (
                "stable_exact_concatenation"
            ):
                raise ValueError(
                    f"Invalid token boundary: {key}"
                )

            for field in NUMERIC_FIELDS:
                if not math.isfinite(float(row[field])):
                    raise ValueError(
                        f"Non-finite value: {key}, {field}"
                    )

            for a, b in (
                (
                    "arm_a_branch_probability_restricted",
                    "arm_b_branch_probability_restricted",
                ),
                (
                    "arm_a_sequence_choice_probability",
                    "arm_b_sequence_choice_probability",
                ),
            ):
                pa, pb = float(row[a]), float(row[b])

                if not (
                    0 <= pa <= 1
                    and 0 <= pb <= 1
                    and abs(pa + pb - 1) <= 1e-6
                ):
                    raise ValueError(
                        f"Invalid probabilities: {key}"
                    )

            mass = float(
                row["choice_branch_vocabulary_mass"]
            )

            if not 0 < mass <= 1.000001:
                raise ValueError(
                    f"Invalid vocabulary mass: {key}"
                )

            rows[key] = row

    if not rows:
        raise ValueError(f"No results in {path}")

    return rows


def compare_group(left, right, keys):
    report = {"paired_rows": len(keys)}

    for field in NUMERIC_FIELDS:
        differences = [
            abs(
                float(left[k][field])
                - float(right[k][field])
            )
            for k in keys
        ]

        report[field] = {
            "mean_absolute_difference":
                statistics.mean(differences),
            "max_absolute_difference":
                max(differences),
        }

    for field in (
        "minitaur_choice_branch",
        "minitaur_choice_sequence",
    ):
        agreement = sum(
            left[k][field] == right[k][field]
            for k in keys
        )

        report[field + "_agreement"] = (
            agreement / len(keys)
        )

    for field in (
        "inference_seconds",
        "peak_gpu_memory_bytes",
    ):
        a = [
            float(left[k][field])
            for k in keys
            if left[k][field]
        ]

        b = [
            float(right[k][field])
            for k in keys
            if right[k][field]
        ]

        report[field] = {
            "reference_mean":
                statistics.mean(a) if a else None,
            "comparison_mean":
                statistics.mean(b) if b else None,
            "reference_max":
                max(a) if a else None,
            "comparison_max":
                max(b) if b else None,
        }

    return report


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reference", required=True, type=Path
    )

    parser.add_argument(
        "--comparison", required=True, type=Path
    )

    parser.add_argument(
        "--output", required=True, type=Path
    )

    args = parser.parse_args()

    left = load_results(args.reference)
    right = load_results(args.comparison)

    if set(left) != set(right):
        raise ValueError(
            "Context/variant sets differ. "
            f"Reference-only: {len(set(left)-set(right))}; "
            f"Comparison-only: {len(set(right)-set(left))}"
        )

    keys = sorted(left)

    for key in keys:
        for field in EXACT_FIELDS:
            if left[key][field] != right[key][field]:
                raise ValueError(
                    f"Metadata mismatch: {key}, {field}"
                )

    report = {
        "reference": str(args.reference),
        "comparison": str(args.comparison),
        "exact_metadata_validation": "PASS",
        "overall": compare_group(
            left, right, keys
        ),
        "by_prompt_variant": {},
    }

    variants = sorted({k[1] for k in keys})

    for variant in variants:
        subset = [
            k for k in keys if k[1] == variant
        ]

        report["by_prompt_variant"][variant] = (
            compare_group(left, right, subset)
        )

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    args.output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
