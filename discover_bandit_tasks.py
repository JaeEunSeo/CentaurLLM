#!/usr/bin/env python3
"""Download Psych-201 and list candidate bandit experiments for task selection.

Psych-201 is distributed as text transcripts plus task/participant metadata. The
actual task parser must be specific to the selected experiment; this script does
not infer rewards or exploration labels from prose.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

KEYWORDS = (
    "bandit",
    "explor",
    "exploit",
    "multi-arm",
    "multi arm",
    "two-armed",
    "three-armed",
    "four-armed",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="marcelbinz/Psych-201")
    parser.add_argument("--out", default="artifacts/task_candidates")
    parser.add_argument(
        "--psych101-only",
        action="store_true",
        help="Keep rows marked as originating in Psych-101 (Psych-201 only).",
    )
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Install with: pip install 'datasets>=3,<5' pandas"
        ) from exc

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(args.dataset, split="train")
    columns = set(dataset.column_names)

    required = {"text", "experiment", "participant"}
    missing = required - columns
    if missing:
        raise SystemExit(f"Dataset is missing required columns: {sorted(missing)}")

    if args.psych101_only and "is_psych101" not in columns:
        raise SystemExit("--psych101-only requires an is_psych101 column.")

    counts: dict[tuple[str, str], dict] = defaultdict(
        lambda: {
            "rows": 0,
            "participants": set(),
            "is_psych101": 0,
            "is_psych101_test": 0,
            "keyword_hits": Counter(),
        }
    )
    examples: dict[tuple[str, str], str] = {}
    matched_rows = 0

    for row in dataset:
        if args.psych101_only and not row.get("is_psych101", False):
            continue

        experiment = str(row.get("experiment", ""))
        study = str(row.get("study", ""))
        text = str(row.get("text", ""))
        haystack = f"{experiment} {study} {text[:5000]}".lower()
        hits = [word for word in KEYWORDS if word in haystack]
        if not hits:
            continue

        key = (study, experiment)
        c = counts[key]
        c["rows"] += 1
        c["participants"].add(str(row.get("participant", "")))
        c["is_psych101"] += int(bool(row.get("is_psych101", False)))
        c["is_psych101_test"] += int(bool(row.get("is_psych101_test", False)))
        c["keyword_hits"].update(hits)
        examples.setdefault(key, text[:1800])
        matched_rows += 1

    candidates = []
    for (study, experiment), c in sorted(counts.items()):
        candidates.append(
            {
                "study": study,
                "experiment": experiment,
                "rows": c["rows"],
                "participants": len(c["participants"]),
                "psych101_rows": c["is_psych101"],
                "psych101_test_rows": c["is_psych101_test"],
                "keyword_hits": dict(c["keyword_hits"]),
                "example_transcript": examples[(study, experiment)],
            }
        )

    json_path = out_dir / "task_candidates.json"
    csv_path = out_dir / "task_candidates.csv"
    json_path.write_text(json.dumps(candidates, indent=2, ensure_ascii=False) + "\n")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "study",
            "experiment",
            "rows",
            "participants",
            "psych101_rows",
            "psych101_test_rows",
            "keyword_hits",
            "example_transcript",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in candidates:
            row = {field: item.get(field, "") for field in fields}
            row["keyword_hits"] = json.dumps(item["keyword_hits"], ensure_ascii=False)
            writer.writerow(row)

    print(f"Dataset: {args.dataset}")
    print(f"Rows matching bandit/exploration keywords: {matched_rows:,}")
    print(f"Candidate study/experiment pairs: {len(candidates):,}")
    print(f"Wrote {json_path} and {csv_path}")
    if not candidates:
        print("No candidates found; inspect the dataset's study/experiment fields manually.")
    else:
        for item in candidates:
            print(
                f"- {item['study']} / {item['experiment']}: "
                f"{item['rows']} rows, {item['participants']} participants, "
                f"Psych-101 test rows={item['psych101_test_rows']}"
            )


if __name__ == "__main__":
    main()
