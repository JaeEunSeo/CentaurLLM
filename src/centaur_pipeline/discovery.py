"""Exploratory/confirmatory feature associations with nuisance adjustment and BH FDR."""
from __future__ import annotations
import numpy as np
from scipy.stats import pearsonr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression

def benjamini_hochberg(pvalues):
    p=np.asarray(pvalues,dtype=float); n=len(p)
    if not n:return p
    order=np.argsort(p); q=np.empty(n); ranked=p[order]*n/(np.arange(n)+1)
    ranked=np.minimum.accumulate(ranked[::-1])[::-1];q[order]=np.minimum(ranked,1.0)
    return q

def _residualize(y, metadata, columns):
    import pandas as pd
    x=metadata[columns].copy()
    categorical=[c for c in columns if x[c].dtype == object or str(x[c].dtype).startswith('category')]
    numeric=[c for c in columns if c not in categorical]
    transformers=[]
    if categorical: transformers.append(("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),categorical))
    if numeric: transformers.append(("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric))
    prep=ColumnTransformer(transformers)
    design=prep.fit_transform(x)
    fitted=LinearRegression().fit(design,np.asarray(y,dtype=float))
    return np.asarray(y,dtype=float)-fitted.predict(design)

def _cluster_bootstrap_corr(x, y, groups, n_boot, rng):
    """Participant-cluster percentile interval for a residualized correlation."""
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);groups=np.asarray(groups,dtype=str)
    unique=np.unique(groups)
    if len(unique)<2 or n_boot<1:return (None,None)
    group_ix={g:np.flatnonzero(groups==g) for g in unique};values=[]
    for _ in range(n_boot):
        sampled=rng.choice(unique,size=len(unique),replace=True)
        ix=np.concatenate([group_ix[g] for g in sampled])
        if np.std(x[ix])>0 and np.std(y[ix])>0:values.append(float(np.corrcoef(x[ix],y[ix])[0,1]))
    if not values:return (None,None)
    return float(np.quantile(values,.025)),float(np.quantile(values,.975))

def discover_feature_associations(activations, metadata, split_column="split", discovery_split="Feature Discovery",
                                  validation_split="Feature Validation", outcomes=("horizon","more_informative_arm_choice_probability","lower_observed_mean_arm_choice_probability"),
                                  nuisance=("experiment_id","information_condition","reward_mean_difference","prompt_token_length","participant_group_id"),
                                  n_boot=500, seed=42):
    """Fit discovery correlations on one split; lock candidate IDs and test on validation split.

    `activations` is [N, F], one row aligned to each metadata row. Participant bootstrap
    is used for uncertainty; no final-evaluation or Psych-101 rows are accepted for discovery.
    """
    import pandas as pd
    meta=metadata.reset_index(drop=True).copy(); acts=np.asarray(activations,dtype=float)
    if acts.ndim!=2 or len(meta)!=len(acts):raise ValueError("Activation rows must align one-to-one with metadata")
    if split_column not in meta:raise ValueError(f"Missing split column: {split_column}")
    allowed={discovery_split,validation_split}
    if not set(meta[split_column].dropna()).issubset(allowed):raise ValueError("Discovery function rejects Final Steering Evaluation and Psych101 holdout rows")
    rng=np.random.default_rng(seed); results=[]
    missing = [o for o in outcomes if o not in meta.columns] # outcome columns missing 오류
    if missing:
        raise ValueError(f"Missing outcome columns: {missing}; available: {sorted(meta.columns)}")
    for outcome in outcomes:
        for f in range(acts.shape[1]):
            row={"feature_id":f,"outcome":outcome,"discovery_n":0,"validation_n":0,"discovery_r":None,"validation_r":None,"discovery_p":None,"validation_p":None}
            for split, prefix in ((discovery_split,"discovery"),(validation_split,"validation")):
                ix=np.flatnonzero((meta[split_column].to_numpy()==split)&meta[outcome].notna().to_numpy())
                if len(ix)<4:continue
                y=meta.iloc[ix][outcome].astype(float).to_numpy()
                cols=[c for c in nuisance if c in meta.columns]
                if cols:y=_residualize(y,meta.iloc[ix],cols)
                x=acts[ix,f]
                if cols:x=_residualize(x,meta.iloc[ix],cols)
                den=np.std(x)*np.std(y)
                r,p=(float(pearsonr(x,y).statistic),float(pearsonr(x,y).pvalue)) if den>0 and len(x)>2 else (0.0,1.0)
                row[f"{prefix}_n"]=len(ix);row[f"{prefix}_r"]=r;row[f"{prefix}_p"]=p
                row[f"{prefix}_n_participants"]=int(meta.iloc[ix]["participant_group_id"].nunique()) if "participant_group_id" in meta else None
            results.append(row)
    if not results:return results
    # FDR family is separately adjusted by outcome on discovery split.
    for outcome in outcomes:
        ix=[i for i,r in enumerate(results) if r["outcome"]==outcome]
        q=benjamini_hochberg([results[i]["discovery_p"] if results[i]["discovery_p"] is not None else 1.0 for i in ix])
        for j,i in enumerate(ix):results[i]["discovery_q_bh"]=float(q[j])
    # Candidate IDs must be preselected from discovery only; validation is confirmatory.
    candidates={r["feature_id"] for r in results if r.get("discovery_q_bh",1)<0.05}
    for r in results:
        r["discovery_candidate"] = r["feature_id"] in candidates
        if not r["discovery_candidate"]:
            continue
        for split,prefix in ((discovery_split,"discovery"),(validation_split,"validation")):
            ix=np.flatnonzero((meta[split_column].to_numpy()==split)&meta[r["outcome"]].notna().to_numpy())
            if len(ix)<4:continue
            cols=[c for c in nuisance if c in meta.columns]
            y=meta.iloc[ix][r["outcome"]].astype(float).to_numpy()
            x=acts[ix,r["feature_id"]]
            if cols:y=_residualize(y,meta.iloc[ix],cols);x=_residualize(x,meta.iloc[ix],cols)
            groups=meta.iloc[ix]["participant_group_id"].astype(str).to_numpy() if "participant_group_id" in meta else np.arange(len(ix)).astype(str)
            lo,hi=_cluster_bootstrap_corr(x,y,groups,n_boot,rng)
            r[f"{prefix}_cluster_bootstrap_ci_low"]=lo;r[f"{prefix}_cluster_bootstrap_ci_high"]=hi
    return results
