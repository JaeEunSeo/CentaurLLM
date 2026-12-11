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

# ---- Exploration effect of a steering run (C-06) and descriptive control comparison (C-03) ----
# directed: Unequal Information ([1,3]) rows, probability of the less-seen arm
# random:   Equal Information ([2,2]) rows, probability of the lower observed-mean arm
# The exploration signal is the horizon contrast: change at horizon 6 minus change at horizon 1.
OUTCOME_SPECS={
    "directed":{"condition":"Unequal Information","probability":"more_informative_arm_branch_probability"},
    "random":{"condition":"Equal Information","probability":"lower_observed_mean_arm_branch_probability"},
}
# Sign of the intended latent change: raising a feature vs. lowering it.
INTERVENTION_SIGN={"add":1,"clamp_floor":1,"amplify":1,"ablate":-1,"suppress_to_zero":-1,"suppress":-1}

def _float(value):
    try:v=float(value)
    except (TypeError,ValueError):return None
    return v if np.isfinite(v) else None

def paired_outcome_deltas(baseline_rows, steered_rows, outcome):
    """Per-context change (steered - baseline) in the outcome probability, joined by unique_prompt_id.

    Returns a list of (participant_group_id, horizon, delta) for rows of the outcome's
    information condition. Every steered row must have a baseline row.
    """
    if outcome not in OUTCOME_SPECS:raise ValueError(f"outcome must be one of {sorted(OUTCOME_SPECS)}")
    spec=OUTCOME_SPECS[outcome];col=spec["probability"]
    base={}
    for row in baseline_rows:
        uid=row.get("unique_prompt_id")
        if not uid:raise ValueError("Baseline row has no unique_prompt_id")
        if uid in base:raise ValueError(f"Duplicate baseline context: {uid}")
        base[uid]=row
    steered_by_id={}
    for row in steered_rows:
        uid=row.get("unique_prompt_id")
        if not uid:raise ValueError("Steered row has no unique_prompt_id")
        if uid in steered_by_id:raise ValueError(f"Duplicate steered context: {uid}")
        steered_by_id[uid]=row
    baseline_outcome={uid:r for uid,r in base.items() if r.get("information_condition")==spec["condition"]}
    steered_outcome={uid:r for uid,r in steered_by_id.items() if r.get("information_condition")==spec["condition"]}
    missing_baseline=sorted(set(steered_outcome)-set(baseline_outcome))
    missing_steered=sorted(set(baseline_outcome)-set(steered_outcome))
    if missing_baseline:raise ValueError(f"Steered row has no baseline row: {missing_baseline[0]}")
    if missing_steered:raise ValueError(f"Steering is missing baseline-matched context: {missing_steered[0]}")
    out=[]
    for uid,s in steered_outcome.items():
        b=baseline_outcome[uid]
        if str(b.get("participant_group_id") or "").strip()!=str(s.get("participant_group_id") or "").strip():
            raise ValueError(f"Baseline/steered participant-group mismatch for {uid}")
        if str(b.get("horizon"))!=str(s.get("horizon")):
            raise ValueError(f"Baseline/steered horizon mismatch for {uid}")
        if b.get("split") is not None and s.get("split") is not None and b.get("split")!=s.get("split"):
            raise ValueError(f"Baseline/steered split mismatch for {uid}")
        pb,ps=_float(b.get(col)),_float(s.get(col))
        if pb is None or ps is None:raise ValueError(f"Missing {col} for {uid}")
        group=str(s.get("participant_group_id") or "").strip()
        if not group:raise ValueError(f"Missing participant_group_id for {uid}")
        try:horizon=str(int(float(s["horizon"])))
        except (TypeError,ValueError):raise ValueError(f"Invalid horizon for {uid}: {s.get('horizon')!r}") from None
        out.append((group,horizon,ps-pb))
    _validate_horizon_clusters(out)
    return out

def horizon_contrast(deltas, horizons=("1","6")):
    """Mean change at horizon 6, at horizon 1, and their difference (the exploration effect)."""
    _validate_horizon_clusters(deltas,horizons)
    h1,h6=horizons
    d1=[d for _,h,d in deltas if h==h1];d6=[d for _,h,d in deltas if h==h6]
    if not d1 or not d6:raise ValueError("Need rows at both horizons")
    return {"delta_h1":float(np.mean(d1)),"delta_h6":float(np.mean(d6)),"effect":float(np.mean(d6)-np.mean(d1)),
            "n_h1":len(d1),"n_h6":len(d6),"n_participant_groups":len({g for g,_,_ in deltas}),
            "estimand":"context-weighted mean change at each horizon; uncertainty resamples participant groups"}


def _validate_horizon_clusters(deltas,horizons=("1","6")):
    h1,h6=horizons
    if not deltas:raise ValueError("Need participant-group rows at both horizons")
    by_group={}
    for row in deltas:
        if len(row)!=3:raise ValueError("Each delta must be (participant_group_id, horizon, value)")
        group,horizon,value=row
        if group is None or not str(group).strip():raise ValueError("Missing participant_group_id")
        if horizon not in horizons:raise ValueError(f"Unexpected horizon {horizon!r}; expected {horizons}")
        try:value=float(value)
        except (TypeError,ValueError):raise ValueError("Horizon delta is not numeric") from None
        if not np.isfinite(value):raise ValueError("Horizon delta must be finite")
        by_group.setdefault(str(group),set()).add(horizon)
    incomplete=[g for g,seen in by_group.items() if h1 not in seen or h6 not in seen]
    if incomplete:raise ValueError(f"Participant groups must have rows at both horizons; incomplete: {incomplete[:3]}")

def bootstrap_horizon_contrast(deltas, n_boot=2000, seed=42, alpha=.05, horizons=("1","6")):
    """Participant-cluster bootstrap CI of the horizon-6 minus horizon-1 change (same groups at both horizons)."""
    if n_boot<1:raise ValueError("n_boot must be at least 1")
    if not 0<alpha<1:raise ValueError("alpha must be between 0 and 1")
    _validate_horizon_clusters(deltas,horizons)
    point=horizon_contrast(deltas,horizons)
    groups=sorted({g for g,_,_ in deltas})
    by={g:([d for gg,h,d in deltas if gg==g and h==horizons[0]],[d for gg,h,d in deltas if gg==g and h==horizons[1]]) for g in groups}
    rng=np.random.default_rng(seed);vals=[]
    for _ in range(n_boot):
        pick=rng.choice(len(groups),size=len(groups),replace=True)
        d1=[x for k in pick for x in by[groups[k]][0]];d6=[x for k in pick for x in by[groups[k]][1]]
        if d1 and d6:vals.append(np.mean(d6)-np.mean(d1))
    lo,hi=(float(np.quantile(vals,alpha/2)),float(np.quantile(vals,1-alpha/2))) if vals else (None,None)
    return {**point,"ci_low":lo,"ci_high":hi,"ci_method":"percentile","n_boot":n_boot,"seed":seed,
            "resampling_unit":"participant_group_id","participant_cluster_rows_resampled_together":True}

def signed_effect(effect, expected_direction, mode):
    """Effect in the hypothesised direction: positive means the run moved behaviour the expected way.

    expected_direction is the sign of the feature's horizon-6 correlation with the outcome
    (C's frozen file); raising a positively related feature should raise the outcome.
    """
    if expected_direction not in (1,-1):raise ValueError("expected_direction must be +1 or -1")
    if mode not in INTERVENTION_SIGN:raise ValueError(f"No intended direction for mode {mode!r}")
    return float(effect)*expected_direction*INTERVENTION_SIGN[mode]

def describe_control_comparison(target, controls):
    """Describe a target's effect relative to deterministically matched controls.

    Nearest-feature controls are not assumed exchangeable with the target, so
    this reports ranks and exceedance counts only; it does not calculate a
    p-value or imply a statistical test.
    """
    target=float(target)
    controls=[float(c) for c in controls]
    if not controls:raise ValueError("Need at least one control")
    if not np.isfinite(target) or not np.all(np.isfinite(controls)):
        raise ValueError("Target and control effects must be finite")
    outperformed=sum(c<target for c in controls)
    at_or_above=len(controls)-outperformed
    pooled=np.asarray([target,*controls],dtype=float)
    greater=int(np.sum(pooled>target));tied=int(np.sum(pooled==target))
    rank_desc=greater+(tied+1)/2
    n=len(controls)
    return {"target_effect":target,"n_controls":n,"n_controls_outperformed":outperformed,
            "n_controls_tied_or_above":at_or_above,
            "descriptive_control_outperformance_fraction":float(outperformed/n),
            "target_rank_descending":float(rank_desc),
            "target_rank_percentile":float((n+1-rank_desc)/n),
            "control_effect_distribution":{"n":n,"mean":float(np.mean(controls)),
                "median":float(np.median(controls)),"sd":float(np.std(controls,ddof=1)) if n>1 else 0.0,
                "min":float(np.min(controls)),"max":float(np.max(controls))}}

def vocabulary_mass_ratio(baseline_rows, steered_rows):
    """Choice-token probability mass kept after steering: mean(steered mass) / mean(baseline mass) on the same contexts."""
    base={r["unique_prompt_id"]:_float(r.get("choice_branch_vocabulary_mass")) for r in baseline_rows}
    pairs=[(base.get(s["unique_prompt_id"]),_float(s.get("choice_branch_vocabulary_mass"))) for s in steered_rows]
    pairs=[(b,s) for b,s in pairs if b is not None and s is not None]
    if not pairs:raise ValueError("No rows with choice_branch_vocabulary_mass in both runs")
    b=np.array([p[0] for p in pairs]);s=np.array([p[1] for p in pairs])
    per_row=s/np.maximum(b,1e-12)
    return {"ratio":float(s.mean()/b.mean()),"per_row_p05":float(np.quantile(per_row,.05)),"n":len(pairs)}
