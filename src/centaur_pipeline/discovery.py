"""Exploratory/confirmatory feature associations with nuisance adjustment and BH FDR."""
from __future__ import annotations
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from scipy.stats import t as t_dist
import warnings
import pandas as pd

def _cluster_robust_corr(X, y, groups): # feature x outcome으로 계산. 한 참가자의 trial을 한 묶음으로 간주.
    """X: [N, F] 잔차화된 feature, y: [N] 잔차화된 outcome.
    feature별 r과 참가자 그룹 cluster-robust p (t 분포, 자유도 G-1)."""
    if y.std()==0: raise ValueError("Outcome has no variance in this split")
    sx = X.std(0); ok = sx > 0                       # 이 split에서 한 번도 안 변하는 feature 제외
    Xs = np.zeros_like(X); Xs[:, ok] = (X[:, ok] - X[:, ok].mean(0)) / sx[ok]
    ys = (y - y.mean()) / y.std()
    _, g = np.unique(groups, return_inverse=True); G = g.max() + 1
    if G<2: raise ValueError("Cluster-robust SE needs at least 2 participant groups")
    sxx = (Xs * Xs).sum(0); sxx[~ok] = 1
    r = (Xs.T @ ys) / sxx                            # 표준화했으므로 기울기 = r
    E = ys[:, None] - Xs * r                         # 잔차
    onehot = np.zeros((len(ys), G)); onehot[np.arange(len(ys)), g] = 1
    S = onehot.T @ (Xs * E)                          # 그룹별 점수 합 [G, F]
    var = (S ** 2).sum(0) / sxx ** 2 * G / (G - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 2 * t_dist.sf(np.abs(r / np.sqrt(var)), G - 1)
    p = np.where(np.isfinite(p), p, 1.0)             # NaN 하나가 BH 전체를 NaN으로 만드는 것 방지
    r[~ok] = 0.0; p[~ok] = 1.0
    return r, p, G

def holm(pvalues): # holm 보정
    p = np.asarray(pvalues, float); m = len(p); order = np.argsort(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m); out[order] = np.minimum(adj, 1.0)
    return out

def benjamini_hochberg(pvalues):
    p=np.asarray(pvalues,dtype=float); n=len(p)
    if not n:return p
    order=np.argsort(p); q=np.empty(n); ranked=p[order]*n/(np.arange(n)+1)
    ranked=np.minimum.accumulate(ranked[::-1])[::-1];q[order]=np.minimum(ranked,1.0)
    return q

def _design(metadata, columns): # 통제변수 설계행렬
    x=metadata[columns].copy()
    categorical=[c for c in columns if x[c].dtype == object or str(x[c].dtype).startswith('category')]
    numeric=[c for c in columns if c not in categorical]
    transformers=[]
    if categorical: transformers.append(("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),categorical))
    if numeric: transformers.append(("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric))
    design=ColumnTransformer(transformers,sparse_threshold=0).fit_transform(x)
    return np.column_stack([np.ones(len(x)),np.asarray(design,dtype=float)])

def _residualize_many(Y, design): # 통제변수 영향 제거
    beta,*_=np.linalg.lstsq(design,Y,rcond=None)
    return Y-design@beta

OUTCOMES={
    "directed":{"column":"more_informative_arm_choice_probability","condition":"Unequal Information","delta":"directed_delta_r"},
    "random":{"column":"lower_observed_mean_arm_choice_probability","condition":"Equal Information","delta":"random_delta_r"},
} # 과제에 따라 outcome이 다름.

def add_delta_r(meta):
    """reward_mean_difference = A 평균 − B 평균
    directed ΔR = 덜 본 arm − 많이 본 arm
    random ΔR = 낮은 arm − 높은 arm = −|rmd|."""
    rmd=pd.to_numeric(meta["reward_mean_difference"],errors="coerce")
    less=meta["more_informative_arm"].fillna("").astype(str)          # 원래 라벨로 저장됨 ("A"/"B" 아님)
    sign=np.where(less==meta["arm_a_original_label"].astype(str),1.0,-1.0)
    meta["directed_delta_r"]=np.where(less!="",rmd*sign,np.nan)
    meta["random_delta_r"]=-rmd.abs()
    return meta

def _corr_cols(X, y): # 상관 한 번에 구하기
    Xc=X-X.mean(0); yc=y-y.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (Xc.T@yc)/np.sqrt((Xc*Xc).sum(0)*(yc@yc))

def _cluster_bootstrap_diff(X1, y1, g1, X6, y6, g6, n_boot, rng):
    units=np.union1d(g1,g6); K=X1.shape[1]
    if len(units)<2 or n_boot<1:return [None]*K,[None]*K
    i1={u:np.flatnonzero(g1==u) for u in units}; i6={u:np.flatnonzero(g6==u) for u in units}
    vals=np.empty((n_boot,K))
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in range(n_boot):
            s=rng.choice(units,size=len(units),replace=True)
            a=np.concatenate([i1[u] for u in s]); c=np.concatenate([i6[u] for u in s])
            vals[b]=_corr_cols(X6[c],y6[c])-_corr_cols(X1[a],y1[a])
        lo,hi=np.nanquantile(vals,[.025,.975],axis=0)
    return [None if np.isnan(v) else float(v) for v in lo],[None if np.isnan(v) else float(v) for v in hi]

def discover_feature_associations(activations, metadata, split_column="split", discovery_split="Feature Discovery",
                                  validation_split="Feature Validation", outcomes=None,
                                  nuisance=("experiment_id","prompt_token_length","participant_group_id"),
                                  horizons=(1,6), n_boot=2000, seed=42, q=0.05, alpha=0.05, chunk=2048):
    outcomes=OUTCOMES if outcomes is None else outcomes
    if not isinstance(outcomes,dict):raise TypeError("outcomes must map name -> {'column', 'condition', 'delta'}")
    h_lo,h_hi=horizons
    meta=metadata.reset_index(drop=True).copy(); acts=np.asarray(activations,dtype=float)
    if acts.ndim!=2 or len(meta)!=len(acts):raise ValueError("Activation rows must align one-to-one with metadata")
    if split_column not in meta:raise ValueError(f"Missing split column: {split_column}")
    if not set(meta[split_column].dropna()).issubset({discovery_split,validation_split}):
        raise ValueError("Discovery function rejects Final Steering Evaluation and Psych101 holdout rows")
    missing=[s["column"] for s in outcomes.values() if s["column"] not in meta.columns]
    if missing:raise ValueError(f"Missing outcome columns: {missing}; available: {sorted(meta.columns)}")
    need=["horizon","participant_group_id"]
    if any(s.get("condition") for s in outcomes.values()):need.append("information_condition")
    if any(s.get("delta") for s in outcomes.values()):need+=["reward_mean_difference","more_informative_arm","arm_a_original_label"]
    missing=[c for c in need if c not in meta.columns]
    if missing:raise ValueError(f"Missing required metadata columns: {missing}")
    if any(s.get("delta") for s in outcomes.values()):meta=add_delta_r(meta)
    rng=np.random.default_rng(seed); split_arr=meta[split_column].to_numpy()
    horizon_arr=pd.to_numeric(meta["horizon"],errors="coerce").to_numpy()
    groups_all=meta["participant_group_id"].astype(str).to_numpy()
    cols=[c for c in nuisance if c in meta.columns]

    def prepare(split, name, h):
        spec=outcomes[name]
        y=pd.to_numeric(meta[spec["column"]],errors="coerce").to_numpy(dtype=float)
        mask=(split_arr==split)&(horizon_arr==h)&np.isfinite(y)
        if spec.get("condition"):mask&=meta["information_condition"].to_numpy()==spec["condition"]
        ix=np.flatnonzero(mask)
        if len(ix)<4:raise ValueError(f"Too few {split} rows for {name} at horizon {h}: {len(ix)}")
        c=cols+([spec["delta"]] if spec.get("delta") else [])
        D=_design(meta.iloc[ix],c) if c else np.ones((len(ix),1))
        return ix,D,_residualize_many(y[ix],D),groups_all[ix]

    def test(split, name, h, ids):
        """ids feature의 r, p (chunk 단위), 행 수, 그룹 수."""
        ix,D,y,g=prepare(split,name,h); rs=[];ps=[];G=0
        for s in range(0,len(ids),chunk):
            r,p,G=_cluster_robust_corr(_residualize_many(acts[np.ix_(ix,ids[s:s+chunk])],D),y,g); rs.append(r);ps.append(p)
        return np.concatenate(rs),np.concatenate(ps),int(len(ix)),int(G)

    def residualized(split, name, h, ids):
        ix,D,y,g=prepare(split,name,h)
        return _residualize_many(acts[np.ix_(ix,ids)],D),y,g

    # 1) Discovery: 모든 feature × outcome × horizon(1, 6)
    results=[]; all_ids=np.arange(acts.shape[1])
    for name in outcomes:
        r1,p1,n1,G1=test(discovery_split,name,h_lo,all_ids)
        r6,p6,n6,G6=test(discovery_split,name,h_hi,all_ids)
        for j in all_ids:
            results.append({"feature_id":int(j),"outcome":name,"discovery_n_h1":n1,"discovery_n_h6":n6,
                            "discovery_groups_h1":G1,"discovery_groups_h6":G6,
                            "discovery_r_h1":float(r1[j]),"discovery_p_h1":float(p1[j]),
                            "discovery_r_h6":float(r6[j]),"discovery_p_h6":float(p6[j]),
                            "discovery_delta_r":float(r6[j]-r1[j]),"discovery_candidate":False})

    # 2) BH: H6 p에만, 전체 (feature, outcome)에 한 번
    for row,qq in zip(results,benjamini_hochberg([row["discovery_p_h6"] for row in results])):
        row["discovery_q_bh_h6"]=float(qq); row["discovery_bh_passed"]=bool(qq<q)

    # 3) BH 통과분만: (r6 − r1) 참가자 bootstrap CI -> 최종 후보
    for name in outcomes:
        rows=[row for row in results if row["outcome"]==name and row["discovery_bh_passed"]]
        if not rows:continue
        ids=[row["feature_id"] for row in rows]
        lo,hi=_cluster_bootstrap_diff(*residualized(discovery_split,name,h_lo,ids),
                                      *residualized(discovery_split,name,h_hi,ids),n_boot,rng)
        for row,l,u in zip(rows,lo,hi):
            row["discovery_delta_ci_low"]=l; row["discovery_delta_ci_high"]=u
            excludes_zero=l is not None and u is not None and (l>0 or u<0)
            row["discovery_candidate"]=bool(excludes_zero and np.sign(row["discovery_delta_r"])==np.sign(row["discovery_r_h6"]))
    cands=[row for row in results if row["discovery_candidate"]]

    # 4) Validation: 최종 후보만 H1·H6 재계산
    for name in outcomes:
        rows=[row for row in cands if row["outcome"]==name]
        if not rows:continue
        ids=np.array([row["feature_id"] for row in rows])
        r1,p1,n1,G1=test(validation_split,name,h_lo,ids)
        r6,p6,n6,G6=test(validation_split,name,h_hi,ids)
        for j,row in enumerate(rows):
            row.update(validation_n_h1=n1,validation_n_h6=n6,validation_groups_h1=G1,validation_groups_h6=G6,
                       validation_r_h1=float(r1[j]),validation_p_h1=float(p1[j]),
                       validation_r_h6=float(r6[j]),validation_p_h6=float(p6[j]),validation_delta_r=float(r6[j]-r1[j]))

    # 5) H6 p에 Holm + 방향 일치
    if cands:
        for row,hh in zip(cands,holm([row["validation_p_h6"] for row in cands])):
            row["validation_p_h6_holm"]=float(hh)
            same_delta=np.sign(row["validation_delta_r"])==np.sign(row["discovery_delta_r"])
            same_h6=np.sign(row["validation_r_h6"])==np.sign(row["discovery_r_h6"])
            row["validation_passed"]=bool(hh<alpha and same_delta and same_h6)
    return results

