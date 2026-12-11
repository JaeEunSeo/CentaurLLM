"""Wilson-style first-free-choice value model and synthetic parameter recovery.

Wilson et al. (2014) specify Q_i = R_i + alpha I_i + B s_i and logistic choice
noise, where B s_i is a spatial side bias. Transcripts have no left/right
position, so this project replaces it with a first-presented-label bias:
P(A) = sigmoid((ΔR + alpha ΔI + first_label_bias) / sigma), where arm A is the
label named first in the instructions; positive first_label_bias favours arm A.
Δinformation is coded +1 for the more informative arm and -1 for the less
informative arm (0 for equal information). We expose
sigma as the logistic scale / choice temperature. This parameterization follows
the paper's stated model terms; the optimizer and expected-likelihood extension
are project implementations, not claimed to be the authors' analysis code.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def choice_probability(mean_difference, information_difference, alpha, first_label_bias, sigma):
    """P(choose arm A); arm A is the label named first in the instructions."""
    if sigma <= 0:raise ValueError("sigma must be positive")
    qdiff=np.asarray(mean_difference)+alpha*np.asarray(information_difference)+first_label_bias
    return expit(qdiff/sigma)

def fit_wilson_model(mean_difference, information_difference, choices_a,
                     expected_probabilities=None, fit_information=True, fit_first_label_bias=True):
    """MLE to sampled choices, or cross-entropy expected-likelihood to model probabilities.

    `choices_a` must be binary A/B outcomes. If expected_probabilities is provided,
    those probabilities are the fractional targets, not sampled pseudo-choices.

    A term whose covariate is zero in every observation is not identifiable
    (e.g. the information bonus in equal-information [2,2] games, Wilson et al.
    2014). Such a term is not fitted and is reported as None with
    `*_identifiable: False`, never as an estimate of 0. A first_label_bias that is
    not fitted (fit_first_label_bias=False) is likewise reported as None.
    """
    x=np.asarray(mean_difference,dtype=float);info=np.asarray(information_difference,dtype=float)
    y=np.asarray(choices_a,dtype=float)
    if not(len(x)==len(info)==len(y)) or len(y)<3:raise ValueError("aligned observations (n>=3) are required")
    for name,arr in (("mean_difference",x),("information_difference",info),("choices_a",y)):
        if not np.all(np.isfinite(arr)):raise ValueError(f"{name} contains missing or non-finite values")
    if expected_probabilities is not None:
        y=np.asarray(expected_probabilities,dtype=float)
        if len(y)!=len(x) or not np.all(np.isfinite(y)) or np.any((y<0)|(y>1)):raise ValueError("expected probabilities must align, be finite and lie in [0,1]")
    if np.any((y!=0)&(y!=1)) and expected_probabilities is None:raise ValueError("sampled choices must be binary")
    if x.ndim != 1 or info.ndim != 1 or y.ndim != 1:
        raise ValueError("mean_difference, information_difference, and choices_a must be 1-D")
    if y.ndim != 1:raise ValueError("choices_a must be 1-D")
    # Reward variation anchors the absolute scale. A known, nonzero constant
    # reward also anchors it when no free first-label intercept is fitted.
    reward_varies=np.ptp(x)>0
    constant_reward=float(x[0])
    requested_bias=bool(fit_first_label_bias)
    scale_anchored=bool(reward_varies or (constant_reward!=0 and not requested_bias))
    intercept=np.ones_like(x)
    base=np.column_stack((x,intercept))
    alpha_identifiable=bool(np.linalg.matrix_rank(np.column_stack((base,info))) > np.linalg.matrix_rank(base))
    fit_information=bool(fit_information and alpha_identifiable)
    bias_design=np.column_stack((x,info if fit_information else np.zeros_like(info)))
    first_label_bias_identifiable=bool(scale_anchored and np.linalg.matrix_rank(np.column_stack((bias_design,intercept))) > np.linalg.matrix_rank(bias_design))
    fit_first_label_bias=bool(requested_bias and first_label_bias_identifiable)

    def objective_for_design(design, theta):
        p=np.clip(expit(design @ theta),1e-12,1-1e-12)
        return float(-np.sum(y*np.log(p)+(1-y)*np.log1p(-p)))

    if not scale_anchored:
        # Fit identifiable coefficient/scale ratios rather than rejecting a
        # constant-reward design. With a free bias, c and b share an intercept;
        # only (c+b)/sigma and, when information varies, alpha/sigma are estimable.
        columns=[];names=[]
        information_varies=np.ptp(info)>0
        if fit_information and information_varies:
            columns.append(info);names.append("alpha_over_sigma")
        if requested_bias:
            columns.append(intercept);names.append("composite_intercept_over_sigma")
        elif not information_varies and np.any(info!=0):
            columns.append(intercept);names.append("composite_log_odds_over_sigma")
        if not columns:
            nll=float(-np.sum(y*np.log(.5)+(1-y)*np.log(.5)))
            return {"success":True,"optimizer_success":True,"optimizer_status":"not_needed_fixed_predictor",
                "message":"No free parameter is identifiable; predictor is fixed at zero","fit_status":"fixed_predictor",
                "n":len(y),"alpha_information_bonus":None,"alpha_identifiable":False,
                "alpha_over_sigma":None,"first_label_bias":None,"first_label_bias_identifiable":False,
                "first_label_bias_fitted":False,"first_label_bias_over_sigma":None,
                "sigma_decision_noise_scale":None,"sigma_identifiable":False,
                "composite_intercept_over_sigma":None,"composite_log_odds_over_sigma":None,
                "negative_log_likelihood":nll,"fit_target":"expected_choice_probability_cross_entropy" if expected_probabilities is not None else "sampled_binary_choice_mle",
                "identifiability_mode":"fixed_predictor","model_probability_interpretation":"conditional choice policy; individual cognitive parameters are not identified"}
        design=np.column_stack(columns)
        result=minimize(lambda theta:objective_for_design(design,theta),np.zeros(len(names)),method="L-BFGS-B",
            bounds=[(-40,40)]*len(names))
        estimates=dict(zip(names,[float(v) for v in result.x]))
        success=bool(result.success)
        return {"success":success,"optimizer_success":success,
            "optimizer_status":"converged" if success else "optimizer_failed","message":str(result.message),
            "fit_status":"reduced_composite" if success else "optimizer_failed","n":len(y),
            "alpha_information_bonus":None,"alpha_identifiable":False,
            "alpha_over_sigma":estimates.get("alpha_over_sigma"),"first_label_bias":None,
            "first_label_bias_identifiable":False,"first_label_bias_fitted":False,
            "first_label_bias_over_sigma":estimates.get("composite_intercept_over_sigma") if constant_reward==0 else None,
            "sigma_decision_noise_scale":None,"sigma_identifiable":False,
            "composite_intercept_over_sigma":estimates.get("composite_intercept_over_sigma"),
            "composite_log_odds_over_sigma":estimates.get("composite_log_odds_over_sigma"),
            "negative_log_likelihood":float(result.fun),
            "fit_target":"expected_choice_probability_cross_entropy" if expected_probabilities is not None else "sampled_binary_choice_mle",
            "identifiability_mode":"reduced_composite","model_probability_interpretation":"conditional choice policy; only the reported coefficient/scale combinations are identified"}
    # Optimize [alpha, first-label bias, log sigma], fixing disabled terms at zero.
    def unpack(theta):
        k=0;alpha=float(theta[k]) if fit_information else 0.;k+=int(fit_information)
        bias=float(theta[k]) if fit_first_label_bias else 0.;k+=int(fit_first_label_bias)
        sigma=float(np.exp(theta[k]))
        return alpha,bias,sigma
    def objective(theta):
        alpha,bias,sigma=unpack(theta);p=np.clip(choice_probability(x,info,alpha,bias,sigma),1e-12,1-1e-12)
        return float(-np.sum(y*np.log(p)+(1-y)*np.log1p(-p)))
    init=([0.] if fit_information else [])+([0.] if fit_first_label_bias else [])+[np.log(max(np.std(x),1.))]
    bounds=([(-200,200)] if fit_information else [])+([(-20,20)] if fit_first_label_bias else [])+[(np.log(1e-3),np.log(1e3))]
    result=minimize(objective,np.array(init),method="L-BFGS-B",bounds=bounds)
    alpha,bias,sigma=unpack(result.x)
    return {"success":bool(result.success),"optimizer_success":bool(result.success),
      "optimizer_status":"converged" if result.success else "optimizer_failed",
      "fit_status":"converged" if result.success else "optimizer_failed","message":str(result.message),"n":len(y),
      "alpha_information_bonus":alpha if fit_information else None,"alpha_identifiable":alpha_identifiable,
      "alpha_over_sigma":alpha/sigma if fit_information else None,
      "first_label_bias":bias if fit_first_label_bias else None,
      "first_label_bias_identifiable":first_label_bias_identifiable,
      "first_label_bias_fitted":bool(fit_first_label_bias),
      "first_label_bias_over_sigma":bias/sigma if fit_first_label_bias else None,
      "sigma_decision_noise_scale":sigma,"sigma_identifiable":scale_anchored,
      "composite_intercept_over_sigma":None,"composite_log_odds_over_sigma":None,
      "negative_log_likelihood":float(result.fun),"identifiability_mode":"full_scale",
      "fit_target":"expected_choice_probability_cross_entropy" if expected_probabilities is not None else "sampled_binary_choice_mle",
      "model_probability_interpretation":"conditional choice policy parameters; not identical to human psychological parameters"}

def recover_parameters(n=5000, alpha=4.0, first_label_bias=.3, sigma=8.0, seed=42):
    rng=np.random.default_rng(seed);x=rng.choice([-12,-8,-4,0,4,8,12],n);info=rng.choice([-1,0,1],n)
    p=choice_probability(x,info,alpha,first_label_bias,sigma);y=rng.binomial(1,p)
    return {"true":{"alpha":alpha,"first_label_bias":first_label_bias,"sigma":sigma},"fit":fit_wilson_model(x,info,y),"n":n,"seed":seed}
