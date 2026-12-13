"""Host-side interval search for independent unidimensional logistic ML scoring."""

import heapq
import warnings
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize_scalar
from flexpyirt.items import DichotomousKernel, FourPLKernel
from flexpyirt.errors import ConvergenceWarning


def supported(prob):
    return (
        not prob.copulas
        and prob.nodes.shape[1] == 1
        and all(
            type(f.kernel) in (DichotomousKernel, FourPLKernel) for f in prob.families
        )
        and any(type(f.kernel) is FourPLKernel for f in prob.families)
    )


def search(a, d, g, u, y, budget=4096, tol=1e-9):
    """Bound log likelihood on [-20,20]; unresolved tail dominance is flagged.

    q=expit(a*t+d). For an observed category, P=c+h*q. Its log derivative
    is a*h*q*(1-q)/(c+h*q). Extrema occur at endpoints or
    q=sqrt(c)/(sqrt(c)+sqrt(c+h)); this formula also covers h<0.
    """
    obs = y >= 0
    a, d, g, u, y = [np.asarray(x)[obs] for x in (a, d, g, u, y)]
    if not len(a):
        return np.nan, np.nan, True, 0
    c = np.where(y == 1, g, 1 - g)
    h = np.where(y == 1, u - g, g - u)
    if np.all(a * h == 0):
        return np.nan, np.nan, False, 0
    if np.all(a * h >= 0):
        return np.inf, np.nan, True, 0
    if np.all(a * h <= 0):
        return -np.inf, np.nan, True, 0
    tiny = np.finfo(float).tiny

    def terms(t):
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(a == 0, d, a * t + d)
            return np.logaddexp(
                np.log(c) - np.logaddexp(0.0, z), np.log(c + h) - np.logaddexp(0.0, -z)
            )

    def f(t):
        return float(terms(t).sum())

    def deriv(q):
        raw = a * h * q * (1 - q) / np.maximum(c * (1 - q) + (c + h) * q, tiny)
        return np.where(c == 0, a * (1 - q), np.where(c + h == 0, -a * q, raw))

    def upper(l, r):
        ql, qr = expit(a * l + d), expit(a * r + d)
        dl, dr = deriv(ql), deriv(qr)
        qc = np.sqrt(c) / (np.sqrt(c) + np.sqrt(c + h))
        dc = deriv(qc)
        inside = (qc >= np.minimum(ql, qr)) & (qc <= np.maximum(ql, qr))
        low = np.minimum(dl, dr)
        high = np.maximum(dl, dr)
        low = np.minimum(low, np.where(inside, dc, low)).sum()
        high = np.maximum(high, np.where(inside, dc, high)).sum()
        fl, fr = f(l), f(r)
        # Each is an independent upper bound. Round-off margin is explicit.
        return (
            min(
                np.maximum(terms(l), terms(r)).sum(),
                fl + max(0.0, high) * (r - l),
                fr + max(0.0, -low) * (r - l),
            )
            + 1e-12
        )

    # Exact two-item monotonicity theorem (common positive slope and guessing).
    if (
        len(a) == 2
        and a[0] == a[1]
        and a[0] > 0
        and g[0] == g[1]
        and g[0] > 0
        and np.all(u == 1)
    ):
        bad = np.flatnonzero(y == 0)
        good = np.flatnonzero(y == 1)
        if len(bad) == len(good) == 1:
            gap = d[bad[0]] - d[good[0]]
            if gap >= np.log((1 - g[0]) / g[0]):
                return -np.inf, np.nan, True, 0

    def tail_proof(sign):
        # Rewrite every q with a negative slope as 1-sigmoid(-z).
        aa = a * sign
        dd = d.copy()
        cc = c.copy()
        hh = h.copy()
        neg = aa < 0
        cc = np.where(neg, cc + hh, cc)
        hh = np.where(neg, -hh, hh)
        dd = np.where(neg, -dd, dd)
        aa = np.abs(aa)
        active = aa > 0
        aa, dd, cc, hh = [v[active] for v in (aa, dd, cc, hh)]
        if np.any(cc <= 0):
            return False
        pos = hh > 0
        minus = hh < 0
        if not np.any(pos):
            return True
        if not np.any(minus):
            return False
        slow = np.min(aa[minus])
        if np.any(aa[pos] < slow):
            return False
        z = aa * (-20.0) + dd
        with np.errstate(over="ignore"):
            lhs = np.sum(hh[pos] / cc[pos] * np.exp(z[pos]))
            mask = minus & (aa == slow)
            rhs = np.sum(-hh[mask] / cc[mask] * expit(z[mask]))
        return np.isfinite(lhs) and lhs < rhs

    proved_left = tail_proof(1.0)
    proved_right = tail_proof(-1.0)
    left_limit = f(-np.inf)
    right_limit = f(np.inf)
    seeds = [-20.0, 20.0]
    for aj, dj in zip(a, d):
        if aj:
            seeds.extend(np.clip((np.array([-8.0, 0.0, 8.0]) - dj) / aj, -20, 20))
    seeds = np.unique(seeds)
    vals = np.array([f(t) for t in seeds])
    k = int(vals.argmax())
    best = float(vals[k])
    tbest = float(seeds[k])
    heap = []
    calls = len(seeds)
    for l, r in zip(seeds[:-1], seeds[1:]):
        heapq.heappush(heap, (-upper(l, r), l, r))
    while heap and -heap[0][0] > best + tol and calls < budget:
        _, l, r = heapq.heappop(heap)
        mid = l + (r - l) / 2
        v = f(mid)
        calls += 1
        if v > best:
            best, tbest = v, mid
        for ll, rr in [(l, mid), (mid, r)]:
            ub = upper(ll, rr)
            if ub > best + tol:
                heapq.heappush(heap, (-ub, ll, rr))
    certified = not heap or -heap[0][0] <= best + tol
    if certified and proved_left and left_limit >= best - tol:
        return -np.inf, np.nan, True, calls
    if certified and proved_right and right_limit >= best - tol:
        return np.inf, np.nan, True, calls
    # Polish within the final local scale, independent of the raw theta metric.
    scale = max(float(np.max(np.abs(a))), 1e-12)
    left = max(-20.0, tbest - 1 / scale)
    right = min(20.0, tbest + 1 / scale)
    opt = minimize_scalar(
        lambda z: -f(tbest + z / scale),
        bounds=((left - tbest) * scale, (right - tbest) * scale),
        method="bounded",
        options={"xatol": 1e-10},
    )
    t = tbest + opt.x / scale
    if f(t) >= best:
        tbest, best = t, f(t)
    # Tail upper bounds cover the entire exterior half-lines by item monotonicity.
    tail_left = float(np.maximum(terms(-np.inf), terms(-20.0)).sum())
    tail_right = float(np.maximum(terms(20.0), terms(np.inf)).sum())
    tail_clear = max(tail_left, tail_right) < best - tol
    if not certified or not tail_clear or abs(tbest) >= 19.99:
        return np.nan, np.nan, False, calls
    q = expit(a * tbest + d)
    p = c + h * q
    dp = a * h * q * (1 - q)
    ddp = a * a * h * q * (1 - q) * (1 - 2 * q)
    info = float(np.sum((dp / p) ** 2 - ddp / p))
    se = 1 / np.sqrt(info) if info > 0 else np.inf
    # Preserve the documented high-SE convention, with an explicit unresolved flag.
    if not np.isfinite(se) or se > 30:
        return np.nan, np.nan, False, calls
    return tbest, se, True, calls


def scores(prob, eta):
    from flexpyirt._scoring import _expand_items

    xi = _expand_items(prob, eta)
    shape = (prob.n_groups, prob.y.shape[1])
    a, d, g, u = [np.empty(shape) for _ in range(4)]
    for fam, v in zip(prob.families, xi):
        v = np.asarray(v)
        cols = np.asarray(fam.columns)
        a[:, cols], d[:, cols] = v[..., 0], v[..., 1]
        if type(fam.kernel) is FourPLKernel:
            g[:, cols], u[:, cols] = v[..., 2], v[..., 3]
        else:
            g[:, cols], u[:, cols] = 0.0, 1.0
    results = [
        search(a[k], d[k], g[k], u[k], np.asarray(y))
        for y, k in zip(prob.y, np.asarray(prob.group))
    ]
    failed = sum(not v[2] for v in results)
    if failed:
        warnings.warn(
            f"ML interval search unresolved for {failed} pattern(s): budget, exterior tail, boundary or high SE; returned NaN.",
            ConvergenceWarning,
            stacklevel=3,
        )
    return np.array([v[0] for v in results]), np.array([v[1] for v in results])
