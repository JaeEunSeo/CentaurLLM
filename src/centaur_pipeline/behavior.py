"""Paired intervention evaluation and participant-clustered bootstrap inference."""
from __future__ import annotations
import numpy as np
from scipy.stats import wilcoxon

def bootstrap_mean_ci(values, groups, n_boot=2000, seed=42, alpha=.05):
    values=np.asarray(values,dtype=float);groups=np.asarray(groups,dtype=str)
    good=np.isfinite(values);values,groups=values[good],groups[good]
    unique=np.unique(groups)
    if not len(unique):return {"mean":None,"ci_low":None,"ci_high":None,"n_groups":0,"n":0}
    rng=np.random.default_rng(seed);means=[]
    group_ix={g:np.flatnonzero(groups==g) for g in unique}
    for _ in range(n_boot):
        sampled=rng.choice(unique,size=len(unique),replace=True)
        vals=np.concatenate([values[group_ix[g]] for g in sampled]);means.append(float(np.mean(vals)))
    return {"mean":float(np.mean(values)),"ci_low":float(np.quantile(means,alpha/2)),"ci_high":float(np.quantile(means,1-alpha/2)),"n_groups":len(unique),"n":len(values)}

def paired_intervention_summary(baseline, intervention, participant_groups, n_boot=2000, seed=42):
    b=np.asarray(baseline,dtype=float);i=np.asarray(intervention,dtype=float);g=np.asarray(participant_groups)
    if not (len(b)==len(i)==len(g)):raise ValueError("Paired arrays must be aligned and equal length")
    delta=i-b
    try:test=wilcoxon(delta,alternative="two-sided",zero_method="wilcox") if np.any(delta) else None
    except ValueError:test=None
    return {"baseline":bootstrap_mean_ci(b,g,n_boot,seed),"intervention":bootstrap_mean_ci(i,g,n_boot,seed),
      "paired_delta":bootstrap_mean_ci(delta,g,n_boot,seed),"paired_wilcoxon_p":float(test.pvalue) if test else None,
      "paired_contexts":len(delta),"interpretation":"lower-mean arm is a behavioral proxy; it is not a ground-truth random-exploration label"}

def dose_response(strengths, probabilities):
    strengths=np.asarray(strengths,dtype=float);probabilities=np.asarray(probabilities,dtype=float)
    if len(strengths)!=len(probabilities):raise ValueError("strengths and probabilities must align")
    return {"n":len(strengths),"slope_probability_per_strength":float(np.polyfit(strengths,probabilities,1)[0]) if len(strengths)>1 else None}

def summarize_paired_rows(rows, probability_column="arm_a_branch_probability_restricted", n_boot=2000, seed=42):
    """Summarize one-to-one baseline/intervention rows on held-out contexts only.

    Rows must contain baseline_probability and intervention_probability for arm A,
    human choice, arm labels, participant group, split, and condition metadata.
    """
    rows=list(rows)
    if not rows:raise ValueError("No paired evaluation rows")
    if any(r.get("split")!="Final Steering Evaluation" for r in rows):
        raise ValueError("Behavioral confirmation accepts Final Steering Evaluation rows only")
    required={"participant_group_id","human_choice","arm_a_original_label","arm_b_original_label",
      "baseline_probability","intervention_probability","horizon","information_condition","experiment_id"}
    missing=required-set(rows[0])
    if missing:raise ValueError(f"Missing paired evaluation fields: {sorted(missing)}")
    groups=[r["participant_group_id"] for r in rows]
    out={"n_contexts":len(rows),"n_participant_groups":len(set(groups)),"probability_column":probability_column,
      "estimand":"paired mean change in arm-A policy probability; participant-cluster bootstrap CI",
      "outcomes":{},"by_condition":{}}
    measures={"arm_a_probability":lambda r:r["intervention_probability"],
      "human_choice_probability":lambda r:(r["intervention_probability"] if r["human_choice"]==r["arm_a_original_label"] else 1-r["intervention_probability"]),
      "more_informative_probability":lambda r:r.get("more_informative_probability"),
      "lower_observed_mean_probability_proxy":lambda r:r.get("lower_mean_probability")}
    base_measures={"arm_a_probability":lambda r:r["baseline_probability"],
      "human_choice_probability":lambda r:(r["baseline_probability"] if r["human_choice"]==r["arm_a_original_label"] else 1-r["baseline_probability"]),
      "more_informative_probability":lambda r:r.get("baseline_more_informative_probability"),
      "lower_observed_mean_probability_proxy":lambda r:r.get("baseline_lower_mean_probability")}
    for name,fn in measures.items():
        pairs=[(base_measures[name](r),fn(r)) for r in rows]
        keep=[j for j,(b,i) in enumerate(pairs) if b is not None and i is not None and np.isfinite(float(b)) and np.isfinite(float(i))]
        if not keep:out["outcomes"][name]={"n":0,"baseline":None,"intervention":None,"paired_delta":None};continue
        b=np.array([float(pairs[j][0]) for j in keep]);i=np.array([float(pairs[j][1]) for j in keep]);g=np.asarray(groups)[keep]
        out["outcomes"][name]={"n":len(keep),"baseline":bootstrap_mean_ci(b,g,n_boot,seed),
          "intervention":bootstrap_mean_ci(i,g,n_boot,seed),"paired_delta":bootstrap_mean_ci(i-b,g,n_boot,seed)}
    for keys in (("experiment_id","horizon","information_condition"),):
        grouped={}
        for r in rows:
            key="|".join(str(r.get(k,"")) for k in keys);grouped.setdefault(key,[]).append(r)
        for key,sub in grouped.items():
            ba=[float(r["baseline_probability"]) for r in sub];ip=[float(r["intervention_probability"]) for r in sub]
            out["by_condition"][key]={"n":len(sub),"baseline_arm_a_probability_mean":float(np.mean(ba)),
              "intervention_arm_a_probability_mean":float(np.mean(ip)),"arm_a_probability_delta_mean":float(np.mean(np.asarray(ip)-np.asarray(ba)))}
    out["lower_observed_mean_probability_proxy_note"]="A behavioral proxy only; it is not a definitive random-exploration label."
    return out
