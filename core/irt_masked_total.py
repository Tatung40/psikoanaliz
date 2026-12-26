"""Observed-form total-score posterior (EAPsum) for GRM, PCM and GPCM under a fixed, noninformative mask.

P(S_M=s|theta) = [z^s] prod_{j in M} sum_k P_j(k|theta) z^k, theta ~ N(0,1).
Items are known; nothing is imputed and no response-pattern EAP is used.
Proof, error bound and the exact mask condition: validation/masked_eapsum/README.md
"""
import numpy as np
from scipy.special import log_expit, log_ndtr, logsumexp

MODELS = ("GRM", "PCM", "GPCM")
STEPS = (.04, .02)  # coarse and fine trapezoid spacing
LIMITS = (20., 40., 80.)  # integration range, widened only when a total is too rare for the tail bound
BOUND = 1e-8  # largest accepted truncation plus discretisation bound
LINEAR_FLOOR = np.log(1e-290)


def category_log_probabilities(model, slopes, locations, categories, theta):
    """List of (nodes, C_j) log-probabilities. The GRM difference is evaluated without cancellation."""
    if model not in MODELS:
        raise ValueError("Unsupported model.")
    a = np.asarray(slopes, float); b = np.asarray(locations, float); t = np.asarray(theta, float)
    out = []
    for j, count in enumerate(np.asarray(categories, int)):
        steps = b[j, :count - 1]
        if count < 2 or len(steps) != count - 1 or not np.isfinite(a[j]) or not np.isfinite(steps).all():
            raise ValueError("Invalid item parameters.")
        u = a[j] * (t[:, None] - steps)
        if model == "GRM":
            gap = a[j] * np.diff(steps)
            if a[j] <= 0 or np.any(gap <= 0):
                raise ValueError("Positive slope and strictly ordered thresholds required.")
            # s(u)-s(v) = s(u) s(-v) (1-exp(v-u)), u-v = gap > 0
            inner = log_expit(u[:, :-1]) + log_expit(-u[:, 1:]) + np.log(-np.expm1(-gap))
            out.append(np.c_[log_expit(-u[:, :1]), inner, log_expit(u[:, -1:])])
        else:
            eta = np.c_[np.zeros(len(t)), np.cumsum(u, axis=1)]
            out.append(eta - logsumexp(eta, axis=1, keepdims=True))
    return out


def total_distribution(probabilities):
    """Coefficients of the product polynomial. Only nonnegative sums and products occur."""
    law = np.ones((len(probabilities[0]), 1))
    for p in probabilities:
        new = np.zeros((len(law), law.shape[1] + p.shape[1] - 1))
        for k in range(p.shape[1]):
            new[:, k:k + law.shape[1]] += law * p[:, k, None]
        law = new
    return law


def log_total_distribution(logs):
    """The same recursion in the log domain, for totals too rare for the linear one."""
    law = np.zeros((len(logs[0]), 1))
    for p in logs:
        new = np.full((len(law), law.shape[1] + p.shape[1] - 1), -np.inf)
        for k in range(p.shape[1]):
            part = new[:, k:k + law.shape[1]]
            np.logaddexp(part, law + p[:, k, None], out=part)
        law = new
    return law


def quadrature_ratio(model, slopes, categories, step):
    """(rho, delta): relative trapezoid error bound, from |p_jk(t+ic)| <= p_jk(t) sec(D_j c/2)^q for |c| <= delta."""
    a = np.abs(np.asarray(slopes, float)); q = 2 if model == "GRM" else 1
    width = a if model == "GRM" else a * (np.asarray(categories) - 1)
    delta = np.linspace(.02, .98, 49) * min(np.pi / max(width.max(), 1e-12), 3.)
    log_rho = (np.log(2) + delta ** 2 / 2 - q * np.log(np.cos(np.outer(delta, width / 2))).sum(1)
               - 2 * np.pi * delta / step - np.log(-np.expm1(-2 * np.pi * delta / step)))
    k = np.argmin(log_rho)
    return np.exp(min(log_rho[k], 0.)), delta[k]


def error_bounds(mean, sd, log_mass, limit, rho, delta):
    """Bounds on |mean error| and |SD error| from truncation at +-limit and the spacing; rounding is separate."""
    log_q, log_phi = log_ndtr(-limit), -.5 * limit ** 2 - .5 * np.log(2 * np.pi)
    # Normal tail moments over |theta| > limit, divided by the posterior normalising mass
    t0, t1, t2 = (2 * np.exp(np.minimum(v - log_mass, 200.)) for v in (log_q, log_phi, np.logaddexp(np.log(limit) + log_phi, log_q)))
    c = np.abs(mean); tail1, tail2 = t1 + c * t0, t2 + 2 * c * t1 + c * c * t0
    if rho >= .5:
        return np.full((2, len(mean)), np.inf)
    high = (1 + rho) / (1 - rho) * (sd ** 2 + tail2) + rho * delta ** 2 / (1 - rho)
    e_mean = (1 + rho) * tail1 + rho * (np.sqrt(high) + delta)
    low = (sd ** 2 * (1 - rho) / (1 + t0) - rho * delta ** 2) / (1 + rho) - e_mean ** 2
    return np.array([e_mean, np.maximum(np.sqrt(high) - sd, sd - np.sqrt(np.maximum(low, 0)))])


def masked_total_posterior(model, slopes, locations, categories, mask, step=STEPS[1]):
    """Posterior mean and SD of theta for every attainable total of the items in the boolean mask."""
    mask = np.asarray(mask, bool)
    if mask.shape != (len(categories),) or not mask.any():
        raise ValueError("At least one observed item is required.")
    pick = np.flatnonzero(mask); a, b, c = (np.asarray(v)[pick] for v in (slopes, locations, categories))
    rho, delta = quadrature_ratio(model, a, c, step)
    for limit in LIMITS:
        # Trapezoid: exponentially convergent here, also where poles near the axis slow Gauss-Hermite.
        half = round(limit / step); theta = np.arange(-half, half + 1) * step
        logw = np.log(step) - .5 * np.log(2 * np.pi) - .5 * theta ** 2
        logs = category_log_probabilities(model, a, b, c, theta)
        with np.errstate(divide="ignore"):
            joint = logw[:, None] + np.log(total_distribution([np.exp(v) for v in logs]))
        logmass = logsumexp(joint, axis=0)
        if not logmass.min() > LINEAR_FLOOR:       # underflow could matter: absolute loss is below 1e-315 per node
            joint = logw[:, None] + log_total_distribution(logs); logmass = logsumexp(joint, axis=0)
        posterior = np.exp(joint - logmass)
        mean = theta @ posterior
        sd = np.sqrt(np.sum(posterior * (theta[:, None] - mean) ** 2, axis=0))
        bound = error_bounds(mean, sd, logmass, limit, rho, delta)
        if (bound <= BOUND).all():
            break
    return dict(theta=mean, SD=sd, log_mass=logmass, bound=bound.max(0), limit=limit)


def score_rows(obj, model, responses, step):
    """Score rows with a fitted model object; rows sharing a mask share one convolution."""
    x = np.asarray(responses, float); par = obj.parameters; categories = np.asarray(obj._n_categories)
    locations = np.asarray(par["thresholds" if model == "GRM" else "steps"], float)
    slopes = np.ones(len(categories)) if model == "PCM" else np.asarray(par["discrimination"], float).ravel()
    probe = np.linspace(-3., 3., 7)
    for j, v in enumerate(category_log_probabilities(model, slopes, locations, categories, probe)):
        if not np.allclose(np.exp(v), obj.probability(probe[:, None], item_idx=j)[:, :v.shape[1]], rtol=0, atol=1e-12):
            raise ValueError("Item parameterisation differs from the fitted model.")
    return rows_by_total(model, slopes, locations, categories, x, step)


def rows_by_total(model, slopes, locations, categories, x, step):
    mean = np.empty(len(x)); sd = mean.copy(); observed = np.isfinite(x)
    masks, group = np.unique(observed, axis=0, return_inverse=True); group = np.ravel(group)
    for g, mask in enumerate(masks):
        rows = np.flatnonzero(group == g); total = np.nansum(x[rows], axis=1).astype(int)
        q = masked_total_posterior(model, slopes, locations, categories, mask, step)
        good = q["bound"][total] <= BOUND          # otherwise NaN, withheld by the caller
        mean[rows] = np.where(good, q["theta"][total], np.nan); sd[rows] = np.where(good, q["SD"][total], np.nan)
    return mean, sd
