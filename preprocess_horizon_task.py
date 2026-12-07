#!/usr/bin/env python3
"""Extract and parse Wilson Horizon Task transcripts from the local Psych-201 cache.

The parser preserves the original transcript and only uses observed choices and
rewards. It never imputes rewards for an unchosen arm.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

REPO = "marcelbinz/Psych-201"
REVISION = "5cf12dfa730bff530e45ee92e2e1c9fb24690e98"
STUDY = "wilson2014humans"
EXPERIMENTS = [f"wilson2014humans/exp{i}.csv" for i in range(1, 6)]
EXPECTED_TRANSCRIPTS = {EXPERIMENTS[0]: 27, EXPERIMENTS[1]: 7, EXPERIMENTS[2]: 70,
                        EXPERIMENTS[3]: 80, EXPERIMENTS[4]: 41}
EXPECTED_TEST_TRANSCRIPTS = 4

GAME_RE = re.compile(r"(?m)^Game\s+(\d+)\. There are\s+(\d+) trials in this game\.")
ARM_RE = re.compile(r"two slot machines, labeled\s+([A-Z])\s+and\s+([A-Z])\.")
EVENT_RE = re.compile(
    r"(?m)^You are instructed to press ([A-Z]) and get (\d+) points\.|"
    r"^You press <<([A-Z])>> and get (\d+) points\."
)


def norm(v: Any) -> str | None:
    return None if v is None else str(v)


def _round_mean(xs: list[float]) -> float | None:
    return (sum(xs) / len(xs)) if xs else None


def parse_transcript(record: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return trial rows and prompt rows. All offsets are Python character offsets."""
    text = record["text"]
    study_id = str(record["study"])
    experiment_id = str(record["experiment"])
    participant_id = norm(record.get("participant"))
    participant_reindexed = norm(record.get("participant_reindexed"))
    transcript_id = f"{study_id}::{experiment_id}::{participant_id}"
    arm_match = ARM_RE.search(text)
    arm_a, arm_b = (arm_match.group(1), arm_match.group(2)) if arm_match else (None, None)
    games = list(GAME_RE.finditer(text))
    if not games:
        raise ValueError("No game headers found")

    preamble = text[:games[0].start()]
    trial_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    for gi, gm in enumerate(games):
        start = gm.start()
        end = games[gi + 1].start() if gi + 1 < len(games) else len(text)
        block = text[start:end]
        game_id = int(gm.group(1))
        total_trials = int(gm.group(2))
        events = list(EVENT_RE.finditer(block))
        observed: list[tuple[re.Match[str], bool, str, int]] = []
        for em in events:
            forced = em.group(1) is not None
            label = em.group(1) if forced else em.group(3)
            reward = int(em.group(2) if forced else em.group(4))
            observed.append((em, forced, label, reward))

        # Experimental horizon is the number of free choices after four instructed trials.
        horizon = total_trials - 4 if total_trials in (5, 10) else None
        forced_events = [x for x in observed if x[1]]
        forced_counts = Counter(x[2] for x in forced_events[:4])
        if len(forced_events) < 4:
            information_condition = "Incomplete"
        elif arm_a is None or arm_b is None:
            information_condition = "Unparsed"
        else:
            ca, cb = forced_counts[arm_a], forced_counts[arm_b]
            pair = sorted((ca, cb))
            if pair == [2, 2]:
                information_condition = "Equal Information"
            elif pair == [1, 3]:
                information_condition = "Unequal Information"
            else:
                information_condition = "Other Sampling"

        # Stable parse of observed events in transcript order. Histories are game-local.
        hist: dict[str, list[float]] = {arm_a: [], arm_b: []} if arm_a and arm_b else {}
        prev_choice: str | None = None
        for ti, (em, forced, chosen, reward) in enumerate(observed, start=1):
            mean_a = _round_mean(hist.get(arm_a, [])) if arm_a else None
            mean_b = _round_mean(hist.get(arm_b, [])) if arm_b else None
            n_a = len(hist.get(arm_a, [])) if arm_a else None
            n_b = len(hist.get(arm_b, [])) if arm_b else None
            if n_a is not None and n_b is not None:
                # Signed information difference: A samples minus B samples.
                info_diff = n_a - n_b
            else:
                info_diff = None
            reward_diff = (mean_a - mean_b) if mean_a is not None and mean_b is not None else None
            is_first_free = (not forced and ti == 5)
            remaining = (horizon - (ti - 5)) if (not forced and horizon is not None and ti >= 5) else None
            # Event span offsets are relative to full transcript.
            event_start = start + em.start()
            chosen_token_start = start + em.start(3 if not forced else 1)
            response_start = start + em.start()
            # The answer begins at the choice marker for free choices.
            answer_start = start + em.start(3) - 3 if not forced else None

            row = {
                "study_id": study_id,
                "experiment_id": experiment_id,
                "participant_id": participant_id,
                "participant_reindexed": participant_reindexed,
                "transcript_id": transcript_id,
                "game_id": game_id,
                "trial_id": ti,
                "total_trials": total_trials,
                "horizon": horizon,
                "remaining_choices": remaining,
                "is_forced_choice": bool(forced),
                "is_first_free_choice": bool(is_first_free),
                "arm_a_original_label": arm_a,
                "arm_b_original_label": arm_b,
                "chosen_arm": chosen,
                "observed_reward": reward,
                "previous_choice": prev_choice,
                "n_samples_a_before_choice": n_a,
                "n_samples_b_before_choice": n_b,
                "reward_history_a_before_choice": list(hist.get(arm_a, [])) if arm_a else [],
                "reward_history_b_before_choice": list(hist.get(arm_b, [])) if arm_b else [],
                "mean_reward_a_before_choice": mean_a,
                "mean_reward_b_before_choice": mean_b,
                "reward_mean_difference": reward_diff,
                "information_condition": information_condition,
                "information_difference": info_diff,
                "is_psych101": bool(record.get("is_psych101", False)),
                "is_psych101_test": bool(record.get("is_psych101_test", False)),
                "game_start_char_offset": start,
                "event_start_char_offset": event_start,
                "choice_answer_char_offset": answer_start,
                "game_event_count": len(events),
                "game_parse_complete": len(events) == total_trials,
            }

            if is_first_free:
                if information_condition == "Unequal Information" and n_a is not None and n_b is not None and n_a != n_b:
                    informative_arm = arm_a if n_a < n_b else arm_b
                    row["more_informative_arm"] = informative_arm
                    row["chose_more_informative_arm"] = chosen == informative_arm
                    row["chose_less_informative_arm"] = chosen != informative_arm
                else:
                    row["more_informative_arm"] = None
                    row["chose_more_informative_arm"] = None
                    row["chose_less_informative_arm"] = None

                if reward_diff is None or reward_diff == 0:
                    higher_arm = lower_arm = None
                    row["observed_mean_tie_or_undefined"] = True
                    row["chose_higher_observed_mean_reward_arm"] = None
                    row["chose_lower_observed_mean_reward_arm"] = None
                else:
                    higher_arm = arm_a if reward_diff > 0 else arm_b
                    lower_arm = arm_b if reward_diff > 0 else arm_a
                    row["observed_mean_tie_or_undefined"] = False
                    row["chose_higher_observed_mean_reward_arm"] = chosen == higher_arm
                    row["chose_lower_observed_mean_reward_arm"] = chosen == lower_arm
                row["higher_observed_mean_arm"] = higher_arm
                row["lower_observed_mean_arm"] = lower_arm
                row["choice_repetition"] = (chosen == prev_choice) if prev_choice is not None else None
                row["low_mean_choice_is_behavioral_proxy_only"] = True

            trial_rows.append(row)

            if not forced:
                # Keep original instructions and exact full-transcript prefix. Cut before <<choice>>.
                prompt_end = answer_start
                if prompt_end is None:
                    raise ValueError(f"Could not locate answer offset: {transcript_id}, game {game_id}")
                local_prefix = preamble + text[start:prompt_end]
                prompt_rows.append({
                    "study_id": study_id,
                    "experiment_id": experiment_id,
                    "participant_id": participant_id,
                    "participant_reindexed": participant_reindexed,
                    "transcript_id": transcript_id,
                    "game_id": game_id,
                    "trial_id": ti,
                    "prompt_variant": "full_prefix_and_game_local",
                    "prompt_full_prefix": text[:prompt_end],
                    "prompt_game_local": local_prefix,
                    "prompt_end_char_offset_in_transcript": prompt_end,
                    "game_start_char_offset_in_transcript": start,
                    "answer_start_char_offset_in_transcript": answer_start,
                    "target_choice": chosen,
                    "target_reward": reward,
                    "is_psych101": bool(record.get("is_psych101", False)),
                    "is_psych101_test": bool(record.get("is_psych101_test", False)),
                })

            # Update only after recording pre-choice histories.
            if chosen in hist:
                hist[chosen].append(float(reward))
            prev_choice = chosen

    return trial_rows, prompt_rows


def extract_records(dataset_name: str = REPO) -> list[dict[str, Any]]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset
    ds = load_dataset(dataset_name, split="train")
    wanted = set(EXPERIMENTS)
    keep = [i for i in range(ds.num_rows)
            if ds[i]["study"] == STUDY and ds[i]["experiment"] in wanted]
    selected = ds.select(keep)
    return [dict(x) for x in selected]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/horizon_preprocessing")
    ap.add_argument("--dataset", default=REPO)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = extract_records(args.dataset)
    if len(records) != sum(EXPECTED_TRANSCRIPTS.values()):
        raise SystemExit(f"Transcript count mismatch: got {len(records)}, expected 225")
    raw = []
    all_trials: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    transcript_counts = Counter()
    for rec in records:
        source = {
            "source_repository": REPO,
            "source_revision": REVISION,
            "source_split": "train",
            "study": rec["study"], "experiment": rec["experiment"],
            "participant": rec["participant"],
            "participant_reindexed": rec.get("participant_reindexed"),
            "is_psych101": rec.get("is_psych101", False),
            "is_psych101_test": rec.get("is_psych101_test", False),
            "RTs": rec.get("RTs"),
            "text": rec["text"],
        }
        raw.append(source)
        transcript_counts[rec["experiment"]] += 1
        try:
            trial_rows, prompt_rows = parse_transcript(rec)
            all_trials.extend(trial_rows)
            prompts.extend(prompt_rows)
            by_game: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for tr in trial_rows:
                by_game[tr["game_id"]].append(tr)
            for gid, trs in by_game.items():
                if len(trs) != trs[0]["total_trials"]:
                    errors.append({"study_id": rec["study"], "experiment_id": rec["experiment"],
                                   "participant_id": rec["participant"], "game_id": gid,
                                   "error_type": "game_trial_count_mismatch",
                                   "expected": trs[0]["total_trials"], "observed": len(trs),
                                   "message": "Observed choice/reward events do not match declared game length."})
                n_forced = sum(x["is_forced_choice"] for x in trs)
                if n_forced != 4:
                    errors.append({"study_id": rec["study"], "experiment_id": rec["experiment"],
                                   "participant_id": rec["participant"], "game_id": gid,
                                   "error_type": "forced_count_mismatch", "expected": 4,
                                   "observed": n_forced, "message": "Expected exactly four instructed choices."})
                if not any(x["is_first_free_choice"] for x in trs):
                    errors.append({"study_id": rec["study"], "experiment_id": rec["experiment"],
                                   "participant_id": rec["participant"], "game_id": gid,
                                   "error_type": "missing_first_free_choice", "expected": 1,
                                   "observed": 0, "message": "Trial 5 first free choice not present."})
        except Exception as e:
            errors.append({"study_id": rec["study"], "experiment_id": rec["experiment"],
                           "participant_id": rec["participant"], "game_id": None,
                           "error_type": "transcript_parse_failure", "expected": None,
                           "observed": None, "message": repr(e)})

    _write_jsonl(out / "wilson_raw_transcripts.jsonl", raw)
    _write_jsonl(out / "horizon_prompts.jsonl", prompts)
    pd.DataFrame(all_trials).to_parquet(out / "horizon_trials.parquet", index=False)
    pd.DataFrame([x for x in all_trials if x.get("is_first_free_choice")]).to_csv(
        out / "horizon_first_free_choices.csv", index=False)
    pd.DataFrame(errors, columns=["study_id", "experiment_id", "participant_id", "game_id",
                                 "error_type", "expected", "observed", "message"]).to_csv(
        out / "parsing_errors.csv", index=False)
    print(json.dumps({"transcripts": len(raw), "trials": len(all_trials),
                      "first_free_choices": sum(x.get("is_first_free_choice", False) for x in all_trials),
                      "prompts": len(prompts), "errors": len(errors),
                      "by_experiment": dict(transcript_counts)}, indent=2))


if __name__ == "__main__":
    main()
