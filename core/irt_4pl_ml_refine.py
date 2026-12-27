"""4PL ML only: post-EM refinement of the same marginal likelihood with the upper asymptote box d in [0, 1].

Python mirt 1.2.0 boxes d to [0.5, 1] inside EM (estimation/base._ITEM_PARAMETER_BOUNDS). On GercekVeri the
R mirt 1.48 optimum has an item with d = .24, so the library EM stops on the artificial d = .5 bound.
This step keeps the library's own a/b/c boxes and Gauss-Hermite N(0,1) quadrature (same objective as the EM
log-likelihood, evaluated without a probability floor and checked against the library value before optimizing), widens only d to [0, 1] (only when an item sits on the d = .5 bound), and accepts the result only if it is a
valid 4PL (a > 0, 0 <= c < d <= 1) with a higher log-likelihood and a vanishing projected gradient. This makes no statement about c and d
being identified: no certification, SE or CI follows from it. MAP fits and all other models are untouched.
Library standard errors belong to the EM point, so after a move they are reported as unknown (NaN): no new
SE/CI is produced. Evidence: validation/evidence/p4_4pl_ml_bound (R mirt 1.48 non-convergence disclosed).
"""
import dataclasses

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_expit

METHOD = "4pl-ml-dbox01-lbfgsb-v3"
STATIONARY = 1e-5       # largest projected gradient per person, the repository's person stationarity limit (core.irt_binary_methods.KKT_TOL)


def _loglik(theta, x, nodes, logw, n_items, grad=False):
    """Marginal log-likelihood and its own gradient in the log domain. With z = a (t - b), P = c + (d - c) logistic(z) and Q = 1 - P,
    log P and log Q are sums of positive terms, so neither tail needs a probability floor. The previous version evaluated the objective at
    max(P, 1e-12) but differentiated the unfloored model, so the optimizer received the gradient of another function."""
    a, b, c, d = (theta[k * n_items:(k + 1) * n_items] for k in range(4))
    t = nodes[:, None] - b; z = a * t; lo, hi = log_expit(-z), log_expit(z)
    with np.errstate(divide="ignore"):
        P, Q = np.logaddexp(np.log(c) + lo, np.log(d) + hi), np.logaddexp(np.log1p(-c) + lo, np.log1p(-d) + hi)
    impossible = np.isneginf(P).all(axis=0)  # c=d=0
    if np.any(x[:, impossible]):
        return (-np.inf, np.full(4 * n_items, np.nan)) if grad else -np.inf
    # At an unobserved impossible category both x log P and the count
    # times its log derivative are zero. Do not evaluate 0 * infinity.
    P[:, impossible] = 0.
    lp = x @ P.T + (1 - x) @ Q.T + logw; top = lp.max(1, keepdims=True); e = np.exp(lp - top)
    total = float((np.log(e.sum(1)) + top[:, 0]).sum())
    if not grad:
        return total
    w = e / e.sum(1, keepdims=True); r = w.T @ x; m = w.T @ (1 - x)       # expected numbers right and wrong at each node
    u, v = r * np.exp(lo - P) - m * np.exp(lo - Q), r * np.exp(hi - P) - m * np.exp(hi - Q)      # times s'(z) = s (1 - s) both ratios stay finite
    g = u * (d - c) * np.exp(hi)
    return total, np.r_[(g * t).sum(0), -(g * a).sum(0), u.sum(0), v.sum(0)]


def _physical(point, n):
    """u = -log((d-c)/(1-c)) >= 0 spans exactly c < d <= 1. No minimum positive gap."""
    c, fraction = point[2*n:3*n], np.exp(-point[3*n:])
    return np.r_[point[:3*n], c + (1 - c) * fraction]


def _loss(point, x, nodes, logw, n):
    value, g = _loglik(_physical(point, n), x, nodes, logw, n, True)
    c, fraction = point[2*n:3*n], np.exp(-point[3*n:])
    gd = g[3*n:]
    return -value, -np.r_[g[:2*n], g[2*n:3*n] + (1 - fraction)*gd, -(1 - c)*fraction*gd]


def _projected(point, gradient, bounds):
    """Physical gradient on the strictly separated face, at actual walls only."""
    lo, hi = np.asarray(bounds).T
    return np.where(((point == lo) & (gradient < 0)) | ((point == hi) & (gradient > 0)), 0., gradient)


def refine_4pl_ml(result, responses, n_quadpts):
    """Return (result, info). result is a new FitResult when the refinement is accepted, else the input."""
    from mirt.estimation.base import _ITEM_PARAMETER_BOUNDS as box
    x = np.asarray(responses, float); model = result.model; n_items = x.shape[1]
    start = np.concatenate([np.ravel(model.parameters[k]) for k in ("discrimination", "difficulty", "guessing", "upper")])
    nodes, weights = np.polynomial.hermite_e.hermegauss(int(n_quadpts)); logw = np.log(weights / weights.sum())
    info = {"method": METHOD, "accepted": False, "logLik_em": float(result.log_likelihood)}
    if not (np.ravel(model.parameters["upper"]) <= box["upper"][0] + 1e-6).any():
        info["reason"] = "no item at the library d = .5 bound; EM result kept unchanged"
        return result, info
    bounds = [box["discrimination"]] * n_items + [box["difficulty"]] * n_items + [box["guessing"]] * n_items + [(0., 1.)] * n_items
    lower, upper = np.asarray(bounds).T
    c, d = start[2*n_items:3*n_items], start[3*n_items:]
    if not ((start >= lower).all() and (start <= upper).all() and np.isfinite(result.log_likelihood) and (c < d).all()):
        info["reason"] = "invalid or flat starting point"
        return result, info
    if abs(_loglik(start, x, nodes, logw, n_items) - result.log_likelihood) > 1e-6 * max(1.0, abs(result.log_likelihood)):
        info["reason"] = "objective mismatch with library EM log-likelihood; refinement not applied"
        return result, info
    chart_bounds = bounds[:3*n_items] + [(0., None)] * n_items
    point = np.r_[start[:3*n_items], -np.log((d-c)/(1-c))]
    for _ in range(5):
        opt = minimize(_loss, point, args=(x, nodes, logw, n_items), jac=True, method="L-BFGS-B",
                       bounds=chart_bounds, options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-7})
        point = opt.x
        physical = _physical(point, n_items)
        ll, g = _loglik(physical, x, nodes, logw, n_items, True)
        g = _projected(physical, g, bounds)
        if np.abs(g).max() <= STATIONARY * len(x) or not np.isfinite(ll):
            break
    a, b, c, d = (physical[k * n_items:(k + 1) * n_items] for k in range(4))
    info.update(logLik=float(ll), projected_gradient=float(np.abs(g).max()), optimizer_success=bool(opt.success), iterations=int(opt.nit))
    valid = bool(np.isfinite(ll) and np.isfinite(physical).all() and (physical >= lower).all() and (physical <= upper).all() and (c < d).all())
    stationary = bool(np.isfinite(g).all() and np.abs(g).max() <= STATIONARY * len(x))
    if not (valid and opt.success and stationary and ll >= max(result.log_likelihood, _loglik(start, x, nodes, logw, n_items))):
        info["reason"] = "refinement not accepted (invalid 4PL, optimizer failure, nonzero projected gradient or no likelihood gain); EM result kept"
        return result, info
    refined = model.copy() if hasattr(model, "copy") else model
    refined.set_parameters(discrimination=a.copy(), difficulty=b.copy(), guessing=c.copy(), upper=d.copy())
    k = result.n_parameters; n = result.n_observations
    unknown = {name: np.full_like(np.asarray(v, float), np.nan) for name, v in result.standard_errors.items()}
    vcov = None if result.vcov is None else np.full(np.shape(result.vcov), np.nan)   # labels kept; values unknown
    new = dataclasses.replace(result, model=refined, log_likelihood=float(ll), aic=float(-2 * ll + 2 * k),
                              bic=float(-2 * ll + k * np.log(n)), standard_errors=unknown, vcov=vcov, se_method=None)
    info.update(accepted=True, logLik_gain=float(ll - result.log_likelihood), n_d_below_half=int((d < 0.5).sum()))
    return new, info


def refine_outcome(outcome, responses):
    """Production entry (library screen, 4PL ML only): PythonMirtResult -> (PythonMirtResult, info)."""
    if outcome.model != "4PL" or getattr(outcome, "estimation", "ML") != "ML":
        return outcome, None
    fit, info = refine_4pl_ml(outcome.fit, responses, outcome.solver_settings.get("n_quadpts", 21))
    return (dataclasses.replace(outcome, fit=fit) if info["accepted"] else outcome), info
