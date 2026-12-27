"""Nominal response model: exact MLE existence and a finite-domain check of the WLE mode, items known.

log p_jk(theta) = a_jk theta + b_jk - log sum_l exp(a_jl theta + b_jl). Category labels carry no order.
Proofs: validation/nominal_modes/README.md
"""
import math
import numpy as np
from scipy.special import logsumexp

BOUNDS = (-6., 6.)      # the registered person search domain
KKT_TOL = 1e-5
WALL = 1e-4          # existing refusal band in irt_polytomous_methods
GAP = 1e-6              # a rival this close to the candidate counts as tied


def _items(slopes, intercepts, responses):
    a, b, x = (np.asarray(v, float) for v in (slopes, intercepts, responses))
    if a.ndim != 2 or a.shape != b.shape or x.shape != (len(a),) or not (np.isfinite(a) & np.isfinite(b)).all():
        raise ValueError("Finite slopes and intercepts, one row per item, and one response per item are required.")
    seen = ~np.isnan(x); code = x[seen]
    if np.any((code < 0) | (code >= a.shape[1]) | (code != np.floor(code))):
        raise ValueError("Responses must be category codes or NaN.")
    a = a[seen]; a = a - a.mean(axis=1, keepdims=True) if len(a) else a      # an item-wise shift cancels
    return a, b[seen], code.astype(int), np.asarray(slopes, float)[seen]


def _cumulants(a, b, theta):
    """Item means and central moments 2..4 of the category slope at each theta; shape (nodes, items)."""
    z = np.atleast_1d(theta)[:, None, None] * a + b
    logp = z - logsumexp(z, axis=2, keepdims=True); p = np.exp(logp)
    m = (p * a).sum(2); d = a - m[:, :, None]
    return logp, m, (p * d ** 2).sum(2), (p * d ** 3).sum(2), (p * d ** 4).sum(2)


LOCATIONS = (1e-9, 1e-7, 1e-5)      # accepted half widths of a proved root interval, relative to max(1, |theta|); the wider ones are
                                    # for slopes so small that rounding of the score hides its sign closer to the root


def decreasing_root(score):
    """(theta, score, curvature) at the root of a decreasing score, or None. score(t) returns the value and minus the derivative.

    A small score is no evidence of closeness to the root when the information is small. The root is returned only if the score is seen to
    change sign within LOCATIONS[-1] of it. Newton steps are taken inside a bracket; every third step halves the bracket, so it always closes."""
    lo, hi = -1., 1.
    while score(lo)[0] <= 0 and lo > -2. ** 60: lo *= 2
    while score(hi)[0] >= 0 and hi < 2. ** 60: hi *= 2
    if not score(lo)[0] > 0 > score(hi)[0]:
        return None
    t = 0.
    for n in range(400):
        g, h = score(t)
        if g > 0: lo = max(lo, t)
        elif g < 0: hi = min(hi, t)
        step = t + g / h if h > 0 else np.inf
        near = LOCATIONS[0] * max(1., abs(t))
        if abs(step - t) <= near / 4 and any(score(t - w * max(1., abs(t)))[0] > 0 > score(t + w * max(1., abs(t)))[0] for w in LOCATIONS):
            t = step if abs(score(step)[0]) < abs(g) else t
            return (t, *score(t))
        t = step if lo < step < hi and n % 3 < 2 else .5 * (lo + hi)
        if hi - lo <= near / 4:
            return (t, *score(t))
    return None


def root_status(t, bounds, score):
    """Strict concavity makes the score signs decisive, even if the root rounds inward."""
    lo, hi = bounds
    if score(lo + WALL) > 0 > score(hi - WALL):
        return "finite" if lo + WALL < t < hi - WALL else "unresolved"
    if score(lo) <= 0 or score(hi) >= 0:
        return "outside_bounds"
    return "boundary"


def _wall_score(a, b, k, prior, t):
    # Sum observed-minus-category slope differences before division.
    # Slow path for cancellation at a wall. Decimal.from_float retains the
    # exact input doubles. Never infer the sign from a rounded Newton iterate.
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 80
        dec = Decimal.from_float
        x = dec(float(t))
        total = -dec(float(prior)) * x
        for slopes, offsets, code in zip(a, b, k):
            s = [dec(float(v)) for v in slopes]
            z = [v*x + dec(float(d)) for v, d in zip(s, offsets)]
            top = max(z)
            weights = [(v-top).exp() for v in z]
            total += sum((s[code]-v)*w for v, w in zip(s, weights)) / sum(weights)
        return total


def nominal_mle(slopes, intercepts, responses, bounds=BOUNDS, prior=0.):
    """prior is the precision of a N(0, 1/prior) density: 0 gives the MLE, otherwise the MAP, which always exists.
    The unconstrained root and its SE are diagnostic only unless status is finite.
    status: finite | boundary | unresolved | outside_bounds | supremum_at_-inf | supremum_at_+inf | nonidentifiable | no_response."""
    a, b, k, raw = _items(slopes, intercepts, responses)
    out = dict(theta=np.nan, SE=np.nan, status="no_response", score=np.nan)
    if not len(k):
        return out
    own = raw[np.arange(len(k)), k]
    if not prior and (np.ptp(raw, axis=1) == 0).all():
        return out | dict(status="nonidentifiable")
    # T equals an end of its range iff every observed slope does, so no floating-point sum is compared.
    if not prior and (own == raw.min(1)).all():
        return out | dict(status="supremum_at_-inf")
    if not prior and (own == raw.max(1)).all():
        return out | dict(status="supremum_at_+inf")
    items = np.arange(len(k))

    def score(t):
        # Slopes relative to each item's most probable category r: T - sum E[a] = sum(a_x - a_r) - sum p (a - a_r).
        # The first sum is exact before rounding, the second vanishes with the information, so neither hides it.
        z = a * t + b; r = z.argmax(1); p = np.exp(z - logsumexp(z, axis=1, keepdims=True)); d = raw - raw[items, r][:, None]
        shift = (p * d).sum(1)
        return (math.fsum(np.r_[own, -raw[items, r]]) - math.fsum((p * d).ravel()) - prior * t,
                float(((p * d ** 2).sum(1) - shift ** 2).sum()) + prior)

    found = decreasing_root(score)
    if found is None:
        return out | dict(status="unresolved")
    t, g, h = found
    if not (h > 1e-290 and np.isfinite(h) and abs(g) <= KKT_TOL):          # below this, probabilities underflow
        return out | dict(status="unresolved")
    def wall(u):
        value = score(u)[0]
        # Cancellation check only, never a tolerance for accepting a root.
        scale = np.ptp(raw, axis=1).sum() * (1 + np.max(abs(raw))*abs(u) + np.max(abs(b))) + abs(prior*u)
        if abs(value) > 64 * np.finfo(float).eps * scale:
            return value
        return _wall_score(raw, b, k, prior, u)

    status = root_status(t, bounds, wall)
    return dict(theta=t, SE=h ** -.5, status=status, score=g)


def wle_objective(a, b, k, theta):
    logp, m, v, c3, m4 = _cumulants(a, b, theta); i = np.arange(len(k)); info = v.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = logp[:, i, k].sum(1) + .5 * np.log(info)
        r = c3.sum(1) / info
        g = (a[i, k] - m).sum(1) + .5 * r
        h = -info + .5 * ((m4 - 3 * v ** 2).sum(1) / info - r ** 2)
    return f, g, h


def certify_wle(slopes, intercepts, responses, theta, bounds=BOUNDS, max_cells=20000):
    """Is theta the only maximum of log L + log(I)/2 on the closed bounds? Nothing is claimed outside them.

    status: certified | not_stationary | not_a_maximum | higher_value | tied_or_unresolved | boundary | no_information
    location_error bounds |theta - exact maximiser| when certified.
    """
    a, b, k, raw = _items(slopes, intercepts, responses)
    D = np.ptp(raw, axis=1) if len(k) else np.zeros(0)
    fail = lambda s: dict(status=s, location_error=np.nan, radius=np.nan)
    if not (D > 0).any():
        return fail("no_information")
    if not (np.isfinite(theta) and bounds[0] + 1e-4 < theta < bounds[1] - 1e-4):
        return fail("boundary")
    third = (D ** 3).sum() / (6 * 3 ** .5) + 3.93 * D.max() ** 3
    loss = (D ** 2).sum() / 4 + (D ** 2).max() / 4         # f'' >= -loss everywhere
    size = np.abs(b).sum() + max(map(abs, bounds)) * np.abs(a).sum()
    return certify_maximum(lambda t: wle_objective(a, b, k, t), theta, third, loss, size, bounds, max_cells)


def certify_maximum(objective, theta, third, loss, size, bounds=BOUNDS, max_cells=20000):
    """The proof shared by the nominal models and GRM: objective(t) gives f, f', f''; |f'''| <= third, f'' >= -loss, size scales rounding."""
    fail = lambda s: dict(status=s, location_error=np.nan, radius=np.nan)
    top, g, h = (float(v[0]) for v in objective(theta))
    if not np.isfinite([top, g, h]).all() or abs(g) > KKT_TOL:
        return fail("not_stationary")
    if h >= -1e-8:
        return fail("not_a_maximum")
    # Around theta: f'' at 256 cell midpoints plus |f'''| <= third gives f'' < 0 on the whole interval, so the
    # stationary point there is unique; it must also stand clear of the values at the ends.
    for radius in .5 * 2. ** -np.arange(12):
        ends = np.array([theta - radius, theta + radius])
        if ends[0] < bounds[0] or ends[1] > bounds[1]:
            continue
        mid = theta + radius * (np.arange(-128, 128) + .5) / 128
        steep = objective(mid)[2].max() + third * radius / 256
        value, slope, _ = objective(ends)
        if steep < 0 and slope[0] > 0 > slope[1] and value.max() < top - 4 * GAP:
            break
    else:
        return fail("tied_or_unresolved")
    fuzz = 1e-10 * (1 + abs(top) + size)
    if fuzz >= GAP / 4:
        return fail("tied_or_unresolved")
    limit = top - GAP
    left, right = [], []
    for u, v in ((bounds[0], theta - radius), (theta + radius, bounds[1])):
        if v > u:
            e = np.linspace(u, v, 65); left.append(e[:-1]); right.append(e[1:])
    left, right = np.concatenate(left), np.concatenate(right); used = 0
    fl, fr = (objective(t)[0] for t in (left, right))
    while len(left):
        used += len(left)
        seen = max(fl.max(), fr.max())
        if not np.isfinite(seen) or seen > top + GAP:
            return fail("higher_value" if np.isfinite(seen) else "tied_or_unresolved")
        if seen + fuzz >= limit or used > max_cells:
            return fail("tied_or_unresolved")
        w = right - left
        open_ = np.maximum(fl, fr) + loss * w ** 2 / 8 + fuzz >= limit
        left, right, fl, fr = left[open_], right[open_], fl[open_], fr[open_]
        mid = .5 * (left + right); fm = objective(mid)[0] if len(mid) else mid
        left, right, fl, fr = np.r_[left, mid], np.r_[mid, right], np.r_[fl, fm], np.r_[fm, fr]
    return dict(status="certified", location_error=abs(g) / -steep, radius=radius)


def diagnose(outcome, responses, method):
    """Attach the MLE existence class or the WLE check to the unchanged production scores of a fitted NRM."""
    from core.irt_polytomous_methods import person_scores
    if outcome.model != "NRM" or method not in ("MLE", "WLE"):
        raise ValueError("NRM with MLE or WLE only.")
    table = person_scores(outcome, responses, method=method); p = outcome.fit.model.parameters
    x = np.asarray(responses, float)
    if method == "MLE":
        rows = [nominal_mle(p["slopes"], p["intercepts"], r) for r in x]
        return table.assign(existence=[r["status"] for r in rows], exact_theta=[r["theta"] for r in rows])
    rows = [certify_wle(p["slopes"], p["intercepts"], r, t) for r, t in zip(x, table["Yetenek (θ)"])]
    return table.assign(mode_check=[r["status"] for r in rows], location_error=[r["location_error"] for r in rows])
