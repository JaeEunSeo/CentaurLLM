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
