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

METHOD = "4pl-ml-dbox01-lbfgsb-v2"
STATIONARY = 1e-5       # largest projected gradient per person, the repository's person stationarity limit (core.irt_binary_methods.KKT_TOL)


def _loglik(theta, x, nodes, logw, n_items, grad=False):
    """Marginal log-likelihood and its own gradient in the log domain. With z = a (t - b), P = c + (d - c) logistic(z) and Q = 1 - P,
    log P and log Q are sums of positive terms, so neither tail needs a probability floor. The previous version evaluated the objective at
    max(P, 1e-12) but differentiated the unfloored model, so the optimizer received the gradient of another function."""
    a, b, c, d = (theta[k * n_items:(k + 1) * n_items] for k in range(4))
    t = nodes[:, None] - b; z = a * t; lo, hi = log_expit(-z), log_expit(z)
    with np.errstate(divide="ignore"):
        P, Q = np.logaddexp(np.log(c) + lo, np.log(d) + hi), np.logaddexp(np.log1p(-c) + lo, np.log1p(-d) + hi)
    if not (np.isfinite(P).all() and np.isfinite(Q).all()):              # d = 0 or c = 1: an impossible category
        return (-np.inf, np.zeros(4 * n_items)) if grad else -np.inf
    lp = x @ P.T + (1 - x) @ Q.T + logw; top = lp.max(1, keepdims=True); e = np.exp(lp - top)
    total = float((np.log(e.sum(1)) + top[:, 0]).sum())
    if not grad:
        return total
    w = e / e.sum(1, keepdims=True); r = w.T @ x; m = w.T @ (1 - x)       # expected numbers right and wrong at each node
    u, v = r * np.exp(lo - P) - m * np.exp(lo - Q), r * np.exp(hi - P) - m * np.exp(hi - Q)      # times s'(z) = s (1 - s) both ratios stay finite
    g = u * (d - c) * np.exp(hi)
    return total, np.r_[(g * t).sum(0), -(g * a).sum(0), u.sum(0), v.sum(0)]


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
    if abs(_loglik(start, x, nodes, logw, n_items) - result.log_likelihood) > 1e-6 * max(1.0, abs(result.log_likelihood)):
        info["reason"] = "objective mismatch with library EM log-likelihood; refinement not applied"
        return result, info
    bounds = [box["discrimination"]] * n_items + [box["difficulty"]] * n_items + [box["guessing"]] * n_items + [(1e-6, 1.0)] * n_items
    # d = 0 with c = 0 gives every correct answer probability 0: never a maximum, and infinite for the line search. Hence d >= 1e-6.
    lo, hi = np.array(bounds).T; point = start
    for _ in range(5):                                     # a restart clears the limited memory; the objective and the bounds stay the same
        opt = minimize(lambda t: tuple(-v for v in _loglik(t, x, nodes, logw, n_items, True)), point, jac=True, method="L-BFGS-B",
                       bounds=bounds, options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-7})
        ll, g = _loglik(opt.x, x, nodes, logw, n_items, True); point = opt.x
        g = np.where((opt.x <= lo + 1e-9) & (g < 0), 0, g); g = np.where((opt.x >= hi - 1e-9) & (g > 0), 0, g)
        if np.abs(g).max() <= STATIONARY * len(x):
            break
    a, b, c, d = (opt.x[k * n_items:(k + 1) * n_items] for k in range(4))
    info.update(logLik=float(ll), projected_gradient=float(np.abs(g).max()), optimizer_success=bool(opt.success), iterations=int(opt.nit))
    valid = bool(np.isfinite(opt.x).all() and (a > 0).all() and (c >= 0).all() and (c < d).all() and (d <= 1).all())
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
