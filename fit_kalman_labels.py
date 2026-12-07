#!/usr/bin/env python3
"""Fit a Kalman explore/exploit model to a drifting four-arm Psych-201 task.

The parser is deliberately strict: it only accepts transcripts whose task
description mentions four options and whose choice/outcome records match the
published Psych-101 transcript form ("You press <<L>> and get 84 points.").
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TASK_RE = re.compile(r"four\s+(?:different\s+)?options", re.IGNORECASE)
ARM_LIST_RE = re.compile(
    r"four\s+(?:different\s+)?options\s+(?:labeled|labelled)\s+(.+?)(?:[.\n]|$)",
    re.IGNORECASE,
)
CHOICE_RE = re.compile(
    r"You\s+press\s*<<\s*([^<>]+?)\s*>>\s*and\s*get\s*"
    r"([+\-−]?\d+(?:\.\d+)?)\s*points?",
    re.IGNORECASE,
)


@dataclass
class Session:
    key: str
    is_test: bool
    choices: np.ndarray
    rewards: np.ndarray


def parse_sessions(dataset, psych101_only: bool, experiment: str, study_filter: str | None) -> list[Session]:
    sessions = []
    for row in dataset:
        text = str(row.get("text", ""))
        study = str(row.get("study", ""))
        experiment_name = str(row.get("experiment", ""))
        if experiment.lower() not in experiment_name.lower():
            continue
        if study_filter and study_filter.lower() not in study.lower():
            continue
        if not TASK_RE.search(text):
            continue
        if psych101_only and not bool(row.get("is_psych101", False)):
            continue
        matches = list(CHOICE_RE.finditer(text))
        if len(matches) < 10:
            continue
        arms = [m.group(1).strip().upper() for m in matches]
        rewards = [float(m.group(2).replace("−", "-")) for m in matches]
        arm_list_match = ARM_LIST_RE.search(text)
        arm_names = (
            re.findall(r"\b[A-Z]\b", arm_list_match.group(1).upper())
            if arm_list_match
            else sorted(set(arms))
        )
        # Prefer the task's declared response keys so unchosen arms are retained.
        if len(arm_names) != 4 or len(set(arm_names)) != 4 or not set(arms).issubset(set(arm_names)):
            continue
        arm_index = {arm: i for i, arm in enumerate(arm_names)}
        participant = str(row.get("participant", "unknown"))
        key = "|".join((study, experiment_name, participant))
        sessions.append(
            Session(
                key=key,
                is_test=bool(row.get("is_psych101_test", False)),
                choices=np.asarray([arm_index[a] for a in arms], dtype=np.int64),
                rewards=np.asarray(rewards, dtype=np.float64),
            )
        )
    return sessions


def prepare_rewards(train_sessions: list[Session], eval_sessions: list[Session]):
    train_rewards = np.concatenate([s.rewards for s in train_sessions])
    center = float(np.mean(train_rewards))
    scale = float(np.std(train_rewards))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Reward standard deviation is zero or invalid.")
    normalize = lambda group: [
        Session(s.key, s.is_test, s.choices, (s.rewards - center) / scale) for s in group
    ]
    return normalize(train_sessions), normalize(eval_sessions), center, scale


def run_session(session: Session, theta: np.ndarray, *, with_bonus: bool, keep_rows: bool):
    log_q, log_r, log_beta = theta[:3]
    rho = float(theta[3]) if with_bonus else 0.0
    lapse = 0.2 / (1.0 + np.exp(-float(theta[4])))
    q = float(np.exp(log_q))
    obs_var = float(np.exp(log_r))
    beta = float(np.exp(log_beta))

    n_arms = 4
    means = np.zeros(n_arms, dtype=np.float64)
    variances = np.full(n_arms, 1.0, dtype=np.float64)
    nll = 0.0
    rows = []

    for trial, (choice, reward) in enumerate(zip(session.choices, session.rewards)):
        prior_var = variances + q
        sd = np.sqrt(prior_var)
        logits = beta * means + rho * sd
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= probs.sum()
        probs = (1.0 - lapse) * probs + lapse / n_arms
        p_choice = max(float(probs[choice]), 1e-12)
        nll -= math.log(p_choice)

        greedy_arm = int(np.argmax(means))
        value_gap = float(means[greedy_arm] - means[choice])
        uncertainty_bonus = float(rho * sd[choice])
        is_exploratory = bool(
            choice != greedy_arm and value_gap > 1e-8 and uncertainty_bonus > value_gap
        )
        if keep_rows:
            rows.append(
                {
                    "session": session.key,
                    "psych101_test": session.is_test,
                    "trial": trial,
                    "choice": int(choice),
                    "reward_z": float(reward),
                    "p_choice": p_choice,
                    "greedy_arm": greedy_arm,
                    "value_gap_from_greedy": value_gap,
                    "chosen_arm_sd": float(sd[choice]),
                    "uncertainty_bonus": uncertainty_bonus,
                    "exploration_label": is_exploratory,
                }
            )

        # Random-walk Kalman prediction followed by a chosen-arm reward update.
        gain = prior_var[choice] / (prior_var[choice] + obs_var)
        means[choice] += gain * (reward - means[choice])
        variances[choice] = max((1.0 - gain) * prior_var[choice], 1e-10)
        variances[np.arange(n_arms) != choice] = prior_var[np.arange(n_arms) != choice]

    return nll, rows


def objective(theta, sessions, with_bonus: bool) -> float:
    return sum(run_session(s, theta, with_bonus=with_bonus, keep_rows=False)[0] for s in sessions)


def fit_model(sessions, with_bonus: bool):
    initial = np.array([math.log(0.05), math.log(0.5), math.log(1.0), 0.0, -3.0])
    bounds = [(-9.0, 3.0), (-9.0, 4.0), (-5.0, 5.0), (-8.0, 8.0), (-8.0, 2.0)]
    result = minimize(
        objective,
        initial,
        args=(sessions, with_bonus),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not result.success and not np.isfinite(result.fun):
        raise RuntimeError(f"Kalman model optimization failed: {result.message}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="marcelbinz/Psych-201")
    parser.add_argument("--out", default="artifacts/kalman")
    parser.add_argument(
        "--all-psych201",
        action="store_true",
        help="Include non-Psych-101 Psych-201 rows; the default keeps Psych-101 rows when flagged.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="Exact or distinctive substring from the experiment column in task_candidates.csv.",
    )
    parser.add_argument("--study", help="Optional exact or distinctive substring from the study column.")
    parser.add_argument(
        "--use-all-for-fit",
        action="store_true",
        help="Fit on all parsed participants instead of using the Psych-101 held-out flag.",
    )
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install dependencies with: pip install -r requirements.txt") from exc

    dataset = load_dataset(args.dataset, split="train")
    has_origin_flag = "is_psych101" in dataset.column_names
    psych101_only = has_origin_flag and not args.all_psych201
    sessions = parse_sessions(dataset, psych101_only, args.experiment, args.study)
    if not sessions:
        raise SystemExit(
            "No matching four-arm sessions found. Run discover_bandit_tasks.py, "
            "inspect the transcript format, and adapt the strict parser if needed."
        )
    if args.use_all_for_fit:
        train_sessions_raw = sessions
        eval_sessions_raw = sessions
    else:
        train_sessions_raw = [s for s in sessions if not s.is_test]
        eval_sessions_raw = [s for s in sessions if s.is_test]
        if not train_sessions_raw or not eval_sessions_raw:
            raise SystemExit(
                "This dataset/task has no usable train/test split. Re-run with --use-all-for-fit "
                "and report that the result is in-sample."
            )
    train_sessions, eval_sessions, reward_center, reward_scale = prepare_rewards(
        train_sessions_raw, eval_sessions_raw
    )

    full = fit_model(train_sessions, with_bonus=True)
    no_bonus = fit_model(train_sessions, with_bonus=False)
    full_test_nll = objective(full.x, eval_sessions, with_bonus=True)
    no_bonus_test_nll = objective(no_bonus.x, eval_sessions, with_bonus=False)

    rows = []
    for session in eval_sessions:
        _, session_rows = run_session(session, full.x, with_bonus=True, keep_rows=True)
        rows.extend(session_rows)

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "kalman_trial_labels.csv", index=False)

    def unpack(theta, with_bonus: bool):
        return {
            "process_variance": float(np.exp(theta[0])),
            "observation_variance": float(np.exp(theta[1])),
            "reward_sensitivity_beta": float(np.exp(theta[2])),
            "uncertainty_bonus_rho": float(theta[3]) if with_bonus else 0.0,
            "lapse_rate": float(0.2 / (1.0 + np.exp(-theta[4]))),
        }

    report = {
        "dataset": args.dataset,
        "psych101_only": psych101_only,
        "task_filter": "four options; four distinct arms; >=10 parseable choice/reward events",
        "n_sessions_total": len(sessions),
        "n_sessions_train": len(train_sessions),
        "n_sessions_eval": len(eval_sessions),
        "n_eval_trials": len(rows),
        "reward_center_raw": reward_center,
        "reward_scale_raw": reward_scale,
        "kalman_with_uncertainty_bonus": {
            "parameters": unpack(full.x, True),
            "train_nll": float(full.fun),
            "eval_nll": float(full_test_nll),
            "optimizer_success": bool(full.success),
            "optimizer_message": str(full.message),
        },
        "kalman_without_uncertainty_bonus": {
            "parameters": unpack(no_bonus.x, False),
            "train_nll": float(no_bonus.fun),
            "eval_nll": float(no_bonus_test_nll),
            "optimizer_success": bool(no_bonus.success),
            "optimizer_message": str(no_bonus.message),
        },
        "eval_mean_nll_per_choice": {
            "with_bonus": float(full_test_nll / max(len(rows), 1)),
            "without_bonus": float(no_bonus_test_nll / max(len(rows), 1)),
        },
        "evaluation_note": "Psych-101 held-out flag is used unless --use-all-for-fit is set.",
        "exploration_label_definition": (
            "chosen arm differs from posterior-mean greedy arm and fitted uncertainty bonus "
            "exceeds its posterior-mean disadvantage"
        ),
    }
    (output_dir / "kalman_model_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote {output_dir / 'kalman_trial_labels.csv'}")
    print(f"Wrote {output_dir / 'kalman_model_summary.json'}")


if __name__ == "__main__":
    main()
