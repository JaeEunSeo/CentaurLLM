"""Human/model baseline summaries; inputs are rows from evaluator CSVs."""
from __future__ import annotations
import csv, json, math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as f: return list(csv.DictReader(f))

def _mean(xs): return sum(xs) / len(xs) if xs else None

def summarize_rows(rows: Iterable[dict], probability_kind: str = "branch") -> dict:
    rows = [r for r in rows if r.get("inference_status", "ok") == "ok"]
    pcol = "human_choice_branch_probability" if probability_kind == "branch" else "human_choice_sequence_probability"
    pA = "arm_a_branch_probability_restricted" if probability_kind == "branch" else "arm_a_sequence_choice_probability"
    pB = "arm_b_branch_probability_restricted" if probability_kind == "branch" else "arm_b_sequence_choice_probability"
    out = {"n": len(rows), "probability_kind": probability_kind}
    out["accuracy"] = _mean([float(r["minitaur_choice"] == r["human_choice"]) for r in rows]) if rows else None
    out["human_choice_nll"] = _mean([-math.log(max(float(r[pcol]), 1e-300)) for r in rows]) if rows else None
    out["mean_choice_branch_vocabulary_mass"] = _mean([float(r["choice_branch_vocabulary_mass"]) for r in rows]) if rows else None
    by = defaultdict(list)
    for r in rows:
        p_a = float(r[pA]); p_b = float(r[pB])
        if r.get("more_informative_arm") in (r.get("arm_a_original_label"), r.get("arm_b_original_label")):
            by[(r["prompt_variant"], r["horizon"], r["information_condition"], "informative")].append(
                p_a if r["more_informative_arm"] == r["arm_a_original_label"] else p_b)
        if r.get("lower_observed_mean_arm") in (r.get("arm_a_original_label"), r.get("arm_b_original_label")):
            by[(r["prompt_variant"], r["horizon"], r["information_condition"], "lower_mean")].append(
                p_a if r["lower_observed_mean_arm"] == r["arm_a_original_label"] else p_b)
    out["group_probability_means"] = {"|".join(k): {"n": len(v), "mean": _mean(v)} for k, v in sorted(by.items())}
    horizon={}
    for condition in sorted({r.get("information_condition","") for r in rows}):
        hs={}
        for h in sorted({r.get("horizon","") for r in rows if r.get("information_condition")==condition}):
            subset=[r for r in rows if r.get("information_condition")==condition and r.get("horizon")==h]
            hs[h]={"n":len(subset),"accuracy":_mean([float(r["minitaur_choice"]==r["human_choice"]) for r in subset]),
              "human_choice_nll":_mean([-math.log(max(float(r[pcol]),1e-300)) for r in subset])}
        horizon[condition]=hs
    out["horizon_effect_by_information_condition"]={"groups":horizon,"note":"Descriptive H6-H1 contrasts; participant-clustered inference is provided by the paired evaluation utilities, not inferred from context-level rows."}
    bins=defaultdict(list)
    for r in rows:
        try:d=float(r["reward_mean_difference"])
        except (KeyError,TypeError,ValueError):continue
        bins["negative" if d<0 else "zero" if d==0 else "positive"].append(float(r[pA]))
    out["arm_a_branch_probability_by_reward_difference_sign"]={k:{"n":len(v),"mean":_mean(v)} for k,v in sorted(bins.items())}
    return out

def paired_prompt_comparison(rows: Iterable[dict], variant_a: str = "full_prefix", variant_b: str = "game_local_with_instructions") -> dict:
    index = {(r["unique_prompt_id"], r["prompt_variant"]): r for r in rows if r.get("inference_status", "ok") == "ok"}
    pairs = []
    for (pid, va), ra in index.items():
        if va != variant_a: continue
        rb = index.get((pid, variant_b))
        if rb:
            pairs.append({"unique_prompt_id": pid,
              "branch_probability_difference_arm_a": float(rb["arm_a_branch_probability_restricted"]) - float(ra["arm_a_branch_probability_restricted"]),
              "sequence_probability_difference_arm_a": float(rb["arm_a_sequence_choice_probability"]) - float(ra["arm_a_sequence_choice_probability"]),
              "choice_agreement": rb["minitaur_choice"] == ra["minitaur_choice"]})
    return {"variant_a": variant_a, "variant_b": variant_b, "paired_n": len(pairs),
      "mean_arm_a_branch_probability_delta": _mean([p["branch_probability_difference_arm_a"] for p in pairs]),
      "choice_agreement": _mean([float(p["choice_agreement"]) for p in pairs]) if pairs else None}

def analyze_file(input_csv: str | Path, output_json: str | Path) -> dict:
    rows = read_csv(input_csv)
    by_variant = {v: summarize_rows([r for r in rows if r["prompt_variant"] == v]) for v in sorted({r["prompt_variant"] for r in rows})}
    result = {"n_rows": len(rows), "variants": by_variant,
      "paired_full_vs_instruction_game_local": paired_prompt_comparison(rows)}
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result
