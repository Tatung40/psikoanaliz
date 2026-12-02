"""Gradient-audited refinement of native PCM/GPCM MAP scores; no item fitting.

Native scoring supplies starts, priors and API result. Only the existing exact
log-space multidimensional partial-credit model is eligible. No EAP, item
estimate, quadrature, covariance, theta box or likelihood is changed.
"""
from copy import copy
import numpy as np
import pandas as pd
from core.irt_mirt_scoring import _LogSpacePartialCredit

KKT_LIMIT = 1e-5  # Existing prospective MICRO_PROTOCOL gate; never relaxed.
REFINE_TARGET = 1e-8
MAX_NEWTON_STEPS = 3
MAX_BACKTRACKS = 12


def projected_gradient(theta, gradient, bounds):
    return float(np.max(np.abs(theta-np.clip(theta-gradient,*bounds))))


def posterior_qgh(model, response, theta, mean, precision):
    """Exact negative log posterior, theta gradient and full joint Hessian."""
    theta=np.asarray(theta,float);delta=theta-mean
    value=float(.5*delta@precision@delta)
    gradient=precision@delta;hessian=precision.copy()
    for i,code in enumerate(response):
        if code<0:
            continue
        lp=model._log_category_probabilities(theta[None,:],i)[0]
        p=np.exp(lp);category=np.arange(len(p));expected=float(p@category)
        variance=float(p@((category-expected)**2))
        a=model.parameters["discrimination"][i]
        value-=float(lp[int(code)])
        gradient=gradient+a*(expected-code)
        hessian=hessian+variance*np.outer(a,a)
    return value,gradient,hessian


def refine_map_scores(fit, responses, raw_score, *, bounds=(-6.,6.)):
    """Return an isolated native ScoreResult and transparent row diagnostics.

    Same fixed-item Gaussian MAP estimand. Refinement is triggered ONLY when
    the native mode fails the existing projected-gradient gate. A failed
    correction is withheld (NaN), never substituted as successful inference.
    MAP curvature SD retains its conditional-curvature meaning, not coverage.
    Fully missing persons keep native prior-only scores internally; the
    production report's existing missing-person suppression remains mandatory.
    """
    if raw_score.method!="MAP":
        raise ValueError("Only MAP scores can be refined")
    model=fit.model
    if type(model) is not _LogSpacePartialCredit or model.n_factors<2:
        return raw_score,pd.DataFrame()
    x=np.asarray(model._validate_polytomous_responses(responses),float)
    if np.isinf(x).any():
        raise ValueError("Infinite responses are not missing")
    # Native validation may retain NaN; normalize only the documented missing sentinel.
    x=np.where(np.isnan(x),-1.,x)
    q=model.n_factors
    mean=np.zeros(q) if fit.latent_mean is None else np.asarray(fit.latent_mean,float)
    covariance=np.eye(q) if fit.latent_covariance is None else np.asarray(fit.latent_covariance,float)
    if (mean.shape!=(q,) or covariance.shape!=(q,q) or
        not np.isfinite(mean).all() or not np.isfinite(covariance).all() or
        not np.allclose(covariance,covariance.T,atol=1e-12,rtol=0)):
        raise ValueError("Invalid MAP latent prior")
    np.linalg.cholesky(covariance)
    precision=np.linalg.solve(covariance,np.eye(q))
    lower,upper=map(float,bounds)
    if not np.isfinite([lower,upper]).all() or lower>=upper:
        raise ValueError("Invalid MAP bounds")
    theta=np.asarray(raw_score.theta,float).copy()
    se=np.asarray(raw_score.standard_error,float).copy()
    if theta.shape!=(len(x),q) or se.shape!=theta.shape:
        raise ValueError("Native MAP result/data shape mismatch")
    ids=list(range(len(x))) if raw_score.person_ids is None else list(raw_score.person_ids)
    if len(ids)!=len(x):
        raise ValueError("Native MAP person IDs mismatch")
    rows=[];cache={}
    for n,response in enumerate(x):
        raw=theta[n].copy();key=(tuple(response),tuple(raw))
        if key not in cache:
            if not np.isfinite(raw).all() or np.any(raw<lower) or np.any(raw>upper):
                raise ValueError("Native MAP returned invalid theta")
            value,g,h=posterior_qgh(model,response,raw,mean,precision)
            before=projected_gradient(raw,g,bounds)
            point=raw.copy();native_value=value;steps=0
            if before>KKT_LIMIT:
                for _ in range(MAX_NEWTON_STEPS):
                    if projected_gradient(point,g,bounds)<=REFINE_TARGET:
                        break
                    # Full observed theta curvature; no pseudoinverse.
                    np.linalg.cholesky(h)
                    direction=np.linalg.solve(h,g);accepted=False
                    for backtrack in range(MAX_BACKTRACKS):
                        candidate=np.clip(point-direction*(.5**backtrack),lower,upper)
                        v1,g1,h1=posterior_qgh(model,response,candidate,mean,precision)
                        rounding=32*np.finfo(float).eps*max(1.,abs(value))
                        if np.isfinite(v1) and v1<=value+rounding:
                            point,value,g,h=candidate,v1,g1,h1
                            steps+=1;accepted=True;break
                    if not accepted:
                        break
            after=projected_gradient(point,g,bounds)
            valid=(np.isfinite(value) and after<=KKT_LIMIT and
                   value<=native_value+32*np.finfo(float).eps*max(1.,abs(native_value)) and
                   np.linalg.eigvalsh(h).min()>0)
            current_se=None
            if steps and valid:
                current_se=np.sqrt(np.diag(np.linalg.solve(h,np.eye(q))))
            cache[key]=(point.copy(),current_se,before,after,native_value,value,steps,valid)
        point,current_se,before,after,v0,v1,steps,valid=cache[key]
        if valid:
            theta[n]=point
            if current_se is not None:
                se[n]=current_se
        else:
            theta[n]=np.nan;se[n]=np.nan
        prior_only=bool(np.all(response<0))
        rows.append(dict(ID=ids[n],Native_optimizer_status="NOT EXPOSED by native ScoreResult",
            Raw_projected_gradient=before,Refined_projected_gradient=after,
            Raw_negative_log_posterior=v0,Refined_negative_log_posterior=v1,
            Refinement_steps=steps,Refinement_success=valid,Prior_only=prior_only,
            Status="PRIOR ONLY / NOT RESPONSE-BASED" if prior_only else
                   "KKT VERIFIED / CONDITIONAL NUMERICAL" if valid else "WITHHELD",
            At_theta_bound=bool(np.any(np.isclose(np.abs(point-lower),0,atol=1e-10,rtol=0)) or
                                np.any(np.isclose(np.abs(point-upper),0,atol=1e-10,rtol=0))),
            **{f"Raw_F{d+1}":np.nan if prior_only else raw[d] for d in range(q)},
            **{f"Refined_F{d+1}":np.nan if prior_only or not valid else point[d] for d in range(q)}))
    result=copy(raw_score);result.theta=theta;result.standard_error=se
    return result,pd.DataFrame(rows)
