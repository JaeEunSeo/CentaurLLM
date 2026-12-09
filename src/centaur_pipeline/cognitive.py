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
from scipy.special import expit, logit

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
    alpha_identifiable=bool(np.any(info!=0))
    fit_information=fit_information and alpha_identifiable
    if not np.any(x!=0) and not np.any(info!=0):
        raise ValueError("reward and information differences are all zero (check that reward/information columns were joined)")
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
    return {"success":bool(result.success),"message":str(result.message),"n":len(y),
      "alpha_information_bonus":alpha if fit_information else None,"alpha_identifiable":alpha_identifiable,
      "first_label_bias":bias if fit_first_label_bias else None,"first_label_bias_fitted":bool(fit_first_label_bias),
      "sigma_decision_noise_scale":sigma,"negative_log_likelihood":float(result.fun),
      "fit_target":"expected_choice_probability_cross_entropy" if expected_probabilities is not None else "sampled_binary_choice_mle",
      "model_probability_interpretation":"conditional choice policy parameters; not identical to human psychological parameters"}

def recover_parameters(n=5000, alpha=4.0, first_label_bias=.3, sigma=8.0, seed=42):
    rng=np.random.default_rng(seed);x=rng.choice([-12,-8,-4,0,4,8,12],n);info=rng.choice([-1,0,1],n)
    p=choice_probability(x,info,alpha,first_label_bias,sigma);y=rng.binomial(1,p)
    return {"true":{"alpha":alpha,"first_label_bias":first_label_bias,"sigma":sigma},"fit":fit_wilson_model(x,info,y),"n":n,"seed":seed}
