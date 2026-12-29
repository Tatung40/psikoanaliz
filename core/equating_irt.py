"""IRT scale linking and IRT true/observed-score equating for dichotomous, polytomous and mixed-format forms.

Parameterizations follow the R package ``plink`` (Weeks, 2010), the independent numerical reference:
  drm  : P = c + (1-c) / (1 + exp(-D a (theta - b)))
  4pl  : P = c + (d-c) logistic(D a (theta-b)), c < d
  rsm  : unit slope, p=(1,location,tau2,...), first step zero, shared steps within form
  grm  : P*_k = 1 / (1 + exp(-D a (theta - b_k))), ordered boundaries b_1 < ... < b_{m-1}
  gpcm : P_k proportional to exp(sum_{v<=k} D a (theta - b_v)); PCM is gpcm with a = 1
  nrm  : P_k proportional to exp(a_k theta + c_k)  (linking only; no score equating)
Linking convention theta_Y = A theta_X + B (form X onto the base scale Y). Category scores are 0..m-1.
Methods: mean/mean, mean/sigma, Haebara and Stocking-Lord (non-symmetric on the base scale, or symmetric).
Equating: IRT true-score equating and IRT observed-score equating (generalized Lord-Wingersky recursion,
synthetic population, equipercentile conversion). Standard errors are not produced (WITHHELD).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize

STATUS = "NUMERICAL REFERENCE: R plink (see validation/equating); inferential outputs WITHHELD"
MODELS = ("drm", "4pl", "rsm", "grm", "gpcm", "nrm")


class Item:
    def __init__(self, model, params, item_id=None):
        if model not in MODELS:
            raise ValueError(f"Desteklenmeyen model: {model}")
        p = np.asarray(params, float)
        if p.ndim != 1 or not len(p) or not np.isfinite(p).all():
            raise ValueError(f"{item_id}: parametreler sonlu olmalı")
        if model == "drm":
            p = np.r_[p, np.zeros(3 - len(p))] if len(p) < 3 else p
            if len(p) != 3 or p[0] <= 0 or not 0 <= p[2] < 1:
                raise ValueError(f"{item_id}: 2 kategorili madde için a > 0 ve 0 <= c < 1 gerekli")
        elif model == "4pl":
            if len(p) != 4 or p[0] <= 0 or not 0 <= p[2] < p[3] <= 1:
                raise ValueError("4PL: a > 0, 0 ≤ c < d ≤ 1")
        elif model == "rsm":
            if len(p) < 3 or p[0] != 1:
                raise ValueError("RSM: a = 1, τ₁ = 0, K ≥ 3")
        elif model in ("grm", "gpcm"):
            if len(p) < 2 or p[0] <= 0:
                raise ValueError(f"{item_id}: a > 0 ve en az bir eşik gerekli")
            if model == "grm" and np.any(np.diff(p[1:]) <= 0):
                raise ValueError(f"{item_id}: GRM eşikleri kesin artan olmalı")
        else:
            if len(p) % 2 or len(p) < 4:
                raise ValueError(f"{item_id}: NRM için eşit sayıda eğim ve kesişim gerekli")
        self.model, self.p, self.id = model, p, item_id

    @property
    def ncat(self):
        return 2 if self.model in ("drm", "4pl") else len(self.p) // 2 if self.model == "nrm" else len(self.p)

    def probs(self, theta, D=1.7):
        t = np.atleast_1d(np.asarray(theta, float))[:, None]
        p = self.p
        if self.model == "drm":
            q = p[2] + (1 - p[2]) / (1 + np.exp(-D * p[0] * (t - p[1])))
            return np.hstack([1 - q, q])
        if self.model == "4pl":
            from scipy.special import expit
            z = D * p[0] * (t - p[1])
            return np.hstack([(1-p[3]) + (p[3]-p[2])*expit(-z), p[2] + (p[3]-p[2])*expit(z)])
        if self.model == "grm":
            s = 1 / (1 + np.exp(-D * p[0] * (t - p[1:])))
            s = np.hstack([np.ones_like(t), s, np.zeros_like(t)])
            return s[:, :-1] - s[:, 1:]
        if self.model == "rsm":
            steps = p[1] + np.r_[0., p[2:]]
            z = np.column_stack([np.zeros(len(t)), np.cumsum(D * (t - steps), axis=1)])
        elif self.model == "gpcm":
            z = np.hstack([np.zeros_like(t), np.cumsum(D * p[0] * (t - p[1:]), axis=1)])
        else:
            k = len(p) // 2
            z = p[:k] * t + p[k:]
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def expected(self, theta, D=1.7):
        if self.model == "nrm":
            raise ValueError("NRM kategorileri sıralı değil; beklenen puan tanımsız")
        return self.probs(theta, D) @ np.arange(self.ncat)

    def to_base(self, A, B):
        """Item on the base (Y) scale for theta_Y = A theta_X + B."""
        if not np.isfinite([A, B]).all() or A <= 0:
            raise ValueError("A > 0, A/B finite")
        p = self.p.copy()
        if self.model == "nrm":
            k = len(p) // 2
            p[:k], p[k:] = p[:k] / A, p[k:] - p[:k] / A * B
        elif self.model == "rsm":
            if A != 1:
                raise ValueError("RSM: A = 1")
            p[1] += B
        elif self.model in ("drm", "4pl"):
            p[0], p[1] = p[0] / A, A * p[1] + B
        else:
            p[0], p[1:] = p[0] / A, A * p[1:] + B
        return Item(self.model, p, self.id)


def anchors(form_x, form_y):
    """Common items matched by identifier; models and category counts must agree."""
    for form in (form_x, form_y):
        steps = [it.p[2:] for it in form if it.model == "rsm"]
        if steps and (len(steps) != len(form) or any(not np.array_equal(v, steps[0]) for v in steps[1:])):
            raise ValueError("RSM: each form requires one shared step vector")
    ix, iy = {i.id: i for i in form_x}, {i.id: i for i in form_y}
    if len(ix) != len(form_x) or len(iy) != len(form_y):
        raise ValueError("Madde kimlikleri form içinde benzersiz olmalı")
    common = [k for k in ix if k in iy]
    if len(common) < 2:
        raise ValueError("En az iki ortak (çapa) madde gerekli")
    for k in common:
        if ix[k].model != iy[k].model or ix[k].ncat != iy[k].ncat:
            raise ValueError(f"Çapa {k}: model veya kategori sayısı formlar arasında farklı")
    return [ix[k] for k in common], [iy[k] for k in common]


def _locations(items):
    out = []
    for it in items:
        if it.model == "nrm":
            raise ValueError("Ortalama/ortalama ve ortalama/sigma NRM için tanımlı değil")
        if it.model == "rsm":
            out.extend(it.p[1] + np.r_[0., it.p[2:]])
        else:
            out += [it.p[1]] if it.model in ("drm", "4pl") else list(it.p[1:])
    return np.asarray(out)


def moment_methods(ax, ay):
    """Mean/mean (slopes and all location parameters) and mean/sigma (location parameters)."""
    bx, by = _locations(ax), _locations(ay)
    if bx.std() <= 0 or by.std() <= 0:
        raise ValueError("Çapa konum parametrelerinin yayılımı sıfır")
    A_ms = by.std() / bx.std()
    A_mm = np.mean([i.p[0] for i in ax]) / np.mean([i.p[0] for i in ay])
    A_gm = float(np.exp(np.mean(np.log([i.p[0] / j.p[0] for i, j in zip(ax, ay)]))))
    return {"mean/mean": dict(A=A_mm, B=by.mean() - A_mm * bx.mean()),
            "mean/sigma": dict(A=A_ms, B=by.mean() - A_ms * bx.mean()),
            "mean/gmean": dict(A=A_gm, B=by.mean() - A_gm * bx.mean())}


def _criterion(coef, ax, ay, theta_y, w_y, theta_x, w_x, method, symmetric, D):
    B, A = coef
    if A <= 0:
        return np.inf
    total = 0.
    parts = [(theta_y, w_y, ay, [i.to_base(A, B) for i in ax])]
    if symmetric:
        parts.append((theta_x, w_x, ax, [i.to_base(1 / A, -B / A) for i in ay]))
    for t, w, target, moved in parts:
        if method == "stocking-lord":
            d = sum(i.expected(t, D) for i in target) - sum(i.expected(t, D) for i in moved)
            loss = d ** 2
        else:  # Haebara: correct-response probability for dichotomous items, all categories for polytomous
            loss = sum(((i.probs(t, D)[:, 1:] - j.probs(t, D)[:, 1:]) ** 2).sum(1) if i.model in ("drm", "4pl")
                       else ((i.probs(t, D) - j.probs(t, D)) ** 2).sum(1) for i, j in zip(target, moved))
        total += float(w @ loss)
    return total


def _moment_starts(ax, ay, fix_A):
    """Moment solutions (B, A) for the same anchors, used only to test the optimum that was found."""
    if ax[0].model == "nrm":  # aY = aX/A and cY = cX - aX B/A; centred over categories, which do not identify a constant
        half = [(i.p.reshape(2, -1) - i.p.reshape(2, -1).mean(1, keepdims=True)) for i in ax + ay]
        (sx, cx), (sy, cy) = np.hstack(half[:len(ax)]), np.hstack(half[len(ax):])
        slope = float(sx @ sy / (sx @ sx))
        return [(float((cx - cy) @ sy / (sy @ sy)), 1 / slope)] if slope > 0 else []
    bx, by = _locations(ax), _locations(ay)
    scales = [fix_A] if fix_A is not None else [np.mean([i.p[0] for i in ax]) / np.mean([i.p[0] for i in ay]),
                                               *([by.std() / bx.std()] if min(bx.std(), by.std()) > 0 else [])]
    return [(float(by.mean() - A * bx.mean()), float(A)) for A in scales]


def characteristic_curve(ax, ay, theta_y, w_y, theta_x=None, w_x=None, *, method="stocking-lord",
                         symmetric=False, D=1.7, start=(0., 1.), fix_A=None):
    if method not in ("stocking-lord", "haebara"):
        raise ValueError("Yöntem stocking-lord veya haebara olmalı")
    if method == "stocking-lord" and any(i.model == "nrm" for i in ax):
        raise ValueError("Stocking-Lord beklenen puan gerektirir; NRM için yalnız Haebara")
    theta_x = theta_y if theta_x is None else theta_x
    w_x = w_y if w_x is None else w_x
    for t, w in ((theta_y, w_y), (theta_x, w_x)):
        t, w = np.asarray(t, float), np.asarray(w, float)
        if (t.ndim != 1 or t.shape != w.shape or not np.isfinite([t,w]).all()
                or np.any(w < 0) or np.unique(t[w > 0]).size < 2 or not np.isfinite(D) or D <= 0):
            raise ValueError("Invalid linking grid, weights or D")
    if any(i.model == "nrm" and not np.ptp(i.p[:i.ncat]) for i in ax + ay):
        raise ValueError("NRM: flat category probabilities")
    # A numerically constant curve cannot identify a link on this grid.
    # Check the actual response coordinates used by the loss, without
    # perturbing asymptotes, changing the objective or selecting a new grid.
    def varying(items, nodes, weights):
        x = np.asarray(nodes)[np.asarray(weights) > 0]
        if method == "stocking-lord":
            return np.ptp(sum(i.expected(x, D) for i in items)) > 0
        return any(np.any(np.ptp(i.probs(x, D), axis=0) > 0) for i in items)
    if not varying(ax, theta_x, w_x) or not varying(ay, theta_y, w_y):
        raise ValueError("Constant anchor response on the integration grid")
    args = (ax, ay, np.asarray(theta_y, float), np.asarray(w_y, float), np.asarray(theta_x, float),
            np.asarray(w_x, float), method, symmetric, D)
    # The criterion can have several local minima. The registered start is kept; it is left only when a moment
    # solution already has a smaller criterion, which proves that the minimum found is not the smallest one.
    moments = [(value, s) for s in _moment_starts(ax, ay, fix_A) for value in [_criterion(s, *args)] if np.isfinite(value)]
    better = lambda fun: [s for value, s in sorted(moments) if value < fun - 1e-9 * (1 + abs(fun))]
    if fix_A is not None:  # Rasch/PCM identification: optimize B only (R equateIRT itmp = 1)
        from scipy.optimize import minimize_scalar
        solve = lambda B0: minimize_scalar(lambda B: _criterion((B, fix_A), *args), bracket=(B0 - 1., B0 + 1.), tol=1e-14)
        r = solve(0.)
        for s in better(r.fun):
            r = min(r, solve(s[0]), key=lambda z: z.fun)
        if not r.success or not np.isfinite([r.fun, r.x]).all() or not varying([i.to_base(fix_A,r.x) for i in ax], theta_y, w_y):
            raise RuntimeError("Bağlama ölçütü yakınsamadı")
        return dict(A=float(fix_A), B=float(r.x), criterion=float(r.fun), method=method, symmetric=symmetric, converged=True)
    f = lambda c: _criterion(c, *args)

    def solve(point):
        a = minimize(f, np.asarray(point, float), method="Nelder-Mead",
                     options=dict(xatol=1e-12, fatol=1e-16, maxiter=20000, maxfev=40000))
        b = minimize(f, a.x, method="BFGS", options=dict(gtol=1e-12))
        return b if b.success and b.fun <= a.fun else a

    best = solve(start)
    for s in better(best.fun):
        best = min(best, solve(s), key=lambda z: z.fun)
    if not best.success or not np.isfinite(best.fun) or not np.isfinite(best.x).all() or best.x[1] <= 0:
        raise RuntimeError("Bağlama ölçütü yakınsamadı")
    if not varying([i.to_base(best.x[1],best.x[0]) for i in ax], theta_y, w_y):
        raise ValueError("Constant transformed anchor response")
    return dict(A=float(best.x[1]), B=float(best.x[0]), criterion=float(best.fun), method=method,
                symmetric=symmetric, converged=True)


def selected_link(form_x, form_y, method, theta, weights, *, D=1.7, symmetric=False, rasch=False):
    """One requested estimand only. A degenerate spread need not prevent a mean shift."""
    ax, ay = anchors(form_x, form_y)
    if any(it.model == "rsm" for it in ax) and not rasch:
        raise ValueError("RSM: A = 1")
    if rasch and any(it.p[0] != 1 or it.model not in ("drm", "gpcm", "rsm")
                     or (it.model == "drm" and it.p[2] != 0) for it in form_x + form_y):
        raise ValueError("Rasch: a = 1, c = 0")
    curve = method.removesuffix(" (A=1)")
    if curve in ("haebara", "stocking-lord") and (method != curve) == rasch:
        return characteristic_curve(ax, ay, theta, weights, method=curve, symmetric=symmetric, D=D,
                                    fix_A=1. if rasch else None)
    bx, by = _locations(ax), _locations(ay)
    if rasch and method == "mean (A=1)":
        A = 1.
    elif not rasch and method == "mean/mean":
        A = np.mean([i.p[0] for i in ax]) / np.mean([i.p[0] for i in ay])
    elif not rasch and method == "mean/gmean":
        A = float(np.exp(np.mean(np.log([i.p[0] / j.p[0] for i, j in zip(ax, ay)]))))
    elif not rasch and method == "mean/sigma":
        if min(bx.std(), by.std()) <= 0:
            raise ValueError("Çapa konum parametrelerinin yayılımı sıfır")
        A = by.std()/bx.std()
    else:
        raise ValueError("Invalid method or scale constraint")
    B = by.mean() - A * bx.mean()
    if not np.isfinite([A, B]).all() or A <= 0:
        raise ValueError("Invalid scale")
    return dict(A=A, B=B)


def link(form_x, form_y, theta, weights, *, D=1.7, symmetric=False, rasch=False):
    """All applicable methods for the registered model."""
    methods = (["mean (A=1)", "haebara (A=1)", "stocking-lord (A=1)"] if rasch else
               ["haebara"] if any(i.model == "nrm" for i in form_x + form_y) else
               ["mean/mean", "mean/sigma", "mean/gmean", "haebara", "stocking-lord"])
    return {m: selected_link(form_x, form_y, m, theta, weights, D=D, symmetric=symmetric, rasch=rasch)
            for m in methods}


# ---------------------------------------------------------------- multiple forms (R equateIRT conventions)
def compose(*links):
    """Chain theta_1 -> theta_2 -> ... : A = A_k A_{k-1}..., B = B_k + A_k B_{k-1} (equateIRT chainec)."""
    A, B = 1., 0.
    for l in links:
        A, B = l["A"] * A, l["B"] + l["A"] * B
    return dict(A=A, B=B)


def inverse(link):
    return dict(A=1 / link["A"], B=-link["B"] / link["A"])


def network(forms, method, theta, weights, *, D=1.7, rasch=False):
    """Direct links for every form pair sharing >= 2 anchors (both directions)."""
    names = list(forms); out = {}
    for i in names:
        for j in names:
            if i == j:
                continue
            if len({k.id for k in forms[i]} & {k.id for k in forms[j]}) < 2:
                continue
            out[(i, j)] = selected_link(forms[i], forms[j], method, theta, weights, D=D, rasch=rasch)
    if not out:
        raise ValueError("Formlar arasında ortak madde ağı yok")
    return out


def paths(direct, start, end, length=None):
    """All simple paths start -> end in the anchor network (optionally of a fixed number of forms)."""
    nodes = {a for a, _ in direct} | {b for _, b in direct}
    if start not in nodes or end not in nodes:
        raise ValueError("Başlangıç veya hedef form ağda yok")
    found, stack = [], [[start]]
    while stack:
        p = stack.pop()
        for (a, b) in direct:
            if a == p[-1] and b not in p:
                q = p + [b]
                if b == end:
                    if length is None or len(q) == length:
                        found.append(q)
                else:
                    stack.append(q)
    if not found:
        raise ValueError(f"{start} ile {end} arasında bağlantı yolu yok (kopuk çapa ağı)")
    return sorted(found, key=len)


def chain(direct, path):
    if len(path) < 2 or len(set(path)) != len(path) or any(pair not in direct for pair in zip(path, path[1:])):
        raise ValueError("Geçersiz yol veya yetersiz ortak madde")
    return compose(*[direct[(a, b)] for a, b in zip(path, path[1:])])


def bisector(direct, start, end):
    """Unweighted bisector over all direct/chain paths (equateIRT bisectorec, weights (1+A^2)^-1/2)."""
    ps = paths(direct, start, end); ls = [chain(direct, p) for p in ps]
    w = np.array([(1 + l["A"] ** 2) ** -.5 for l in ls])
    return dict(A=float(w @ [l["A"] for l in ls] / w.sum()), B=float(w @ [l["B"] for l in ls] / w.sum()),
                paths=[".".join(p) for p in ps])


# ---------------------------------------------------------------- equating (forms on the common scale)
def tcc(items, theta, D=1.7):
    return sum(i.expected(theta, D) for i in items)


def _true_curve(items, D):
    """Compile the ordered-item score and a cancellation-safe root residual.

    Each binary/GRM step contributes its nearer asymptote plus a signed
    logistic tail. Each partial-credit item contributes its modal category
    plus the softmax-weighted offsets from that category. Keep the tails
    separate until *after* subtracting the requested integer.
    """
    from math import exp, expm1, fsum, isfinite, log, tanh

    if not items or not isfinite(D) or D <= 0:
        raise ValueError("True scores require a nonempty form and finite D > 0")
    logistic, partial = [], []
    for item in items:
        a, b, *rest = map(float, item.p)
        rate = float(D) * a
        if not 0 < rate < float("inf"):
            raise ValueError("Nonfinite or zero logit scale")
        if item.model in ("drm", "4pl"):
            logistic.append((rate, b, rest[0], rest[1] if item.model == "4pl" else 1.0))
        elif item.model == "grm":
            logistic.extend((rate, cut, 0., 1.) for cut in [b, *rest])
        elif item.model in ("gpcm", "rsm"):
            steps = [b, *([b + tau for tau in rest] if item.model == "rsm" else rest)]
            partial.append((rate, steps))
        else:
            raise ValueError("Unordered categories have no true score")

    # Equivalent centered formulas avoid rounding tiny logits to a
    # constant probability when all weights are within a factor of two.
    log_two = log(2.)

    def value(theta, score=None):
        base = [] if score is None else [-float(score)]
        tails = []
        for rate, b, lo, hi in logistic:
            z = rate * (theta - b)
            if not isfinite(z):
                raise ValueError("Nonfinite true-score logit")
            if abs(z) <= log_two:
                base.extend((lo / 2, hi / 2))
                tails.append((0., (hi - lo) * tanh(z / 2) / 2))
                continue
            base.append(hi if z > 0 else lo)
            exponent = -abs(z)
            tails.append((exponent, ((lo - hi) if z > 0 else (hi - lo)) / (1 + exp(exponent))))
        for rate, steps in partial:
            logits = [0.]
            for cut in steps:
                logits.append(logits[-1] + rate * (theta - cut))
            if not all(map(isfinite, logits)):
                raise ValueError("Nonfinite true-score logit")
            peak = max(logits)
            relative = [v - peak for v in logits]
            mass = fsum(exp(v) for v in relative)
            if min(relative) >= -log_two:
                center = len(steps) / 2
                base.append(center)
                # sum(j-center) = 0, so expm1 retains the first-order signal.
                tails.extend((0., (j - center) * expm1(v) / mass) for j, v in enumerate(relative))
            else:
                mode = logits.index(peak)
                base.append(mode)
                tails.extend((v, (j - mode) / mass) for j, v in enumerate(relative) if j != mode)

        offset = fsum(base)
        # If the base cancels exactly, scale the entire residual by one
        # positive factor. Even two subnormal tails can identify a root.
        shift = max(v for v, _ in tails) if score is not None and offset == 0 else 0.
        return fsum([offset] + [w * exp(v - shift) for v, w in tails])

    return value


def _true_inverse(curve, score):
    """Bracket a strictly interior score without imposing a latent support."""
    from sys import float_info

    # The TCC derivative is positive (logistic derivatives or D*a times
    # category variance). The open-range check gives opposite signs at
    # infinity. Doubling reaches the finite root or exhausts binary64.
    def residual(t):
        return curve(t, score)

    f0 = residual(0.)
    if f0 == 0:
        return 0.
    left, right = 0., (1. if f0 < 0 else -1.)
    while True:
        f = residual(right)
        if f == 0:
            return right
        if (f < 0) != (f0 < 0):
            return brentq(residual, *sorted((left, right)), xtol=1e-14, rtol=1e-15, maxiter=500)
        if abs(right) == float_info.max:
            raise ValueError("No representable finite true-score root")
        left = right
        right = (2 * right if abs(right) <= float_info.max / 2
                 else (float_info.max if right > 0 else -float_info.max))


def true_score(form_x, form_y, D=1.7):
    """IRT true-score equating; X items must already be on the Y scale."""
    from math import fsum

    form_x, form_y = list(form_x), list(form_y)
    items = form_x + form_y
    if any(i.model == "nrm" for i in items):
        raise ValueError("NRM için puan eşitleme reddedildi (sıralı olmayan kategoriler)")
    four = any(i.model == "4pl" for i in items)
    if four and not all(i.model == "4pl" for i in items):
        raise ValueError("Mixed 4PL true-score conversion is unsupported")
    x, y = _true_curve(form_x, D), _true_curve(form_y, D)
    lower = [float(i.p[2]) for i in form_x if i.model in ("drm", "4pl")]
    upper = [float(i.p[3]) if four else i.ncat - 1 for i in form_x]
    lo_x = fsum(lower)
    lo_y = fsum(i.p[2] for i in form_y if i.model == "drm")
    hi_y = sum(i.ncat - 1 for i in form_y)
    scores = np.arange(sum(i.ncat - 1 for i in form_x) + 1)
    th, eq = np.full(len(scores), np.nan), np.full(len(scores), np.nan)
    for k in range(len(scores)):
        if fsum([*lower, -k]) >= 0:
            if not four:
                eq[k] = k * lo_y / lo_x if lo_x > 0 else 0.
        elif fsum([*upper, -k]) <= 0:
            if not four:
                eq[k] = hi_y
        else:
            root = _true_inverse(x, k)
            # Extreme location/scale may leave no representable inverse.
            # Enforce the existing 1e-4 score-table agreement requirement
            # on X itself before reporting a conversion on Y.
            if not np.isfinite(root) or abs(x(root) - k) > 1e-4:
                raise ValueError("True-score inverse failed the score round trip")
            th[k], eq[k] = root, y(root)
    return dict(score=scores, theta=th, y_equivalent=eq)


def score_distribution(items, theta, weights, D=1.7):
    """Generalized Lord-Wingersky recursion (category convolution) marginalized over the quadrature."""
    w = np.asarray(weights, float)
    if (w.ndim != 1 or w.shape != np.shape(theta) or not np.isfinite([theta,w]).all()
            or np.any(w < 0) or not 0 < w.sum() < np.inf):
        raise ValueError("Geçersiz latent ağırlıklar")
    dist = np.ones((len(w), 1))
    for it in items:
        P = it.probs(theta, D)
        new = np.zeros((len(w), dist.shape[1] + it.ncat - 1))
        for k in range(it.ncat):
            new[:, k:k + dist.shape[1]] += dist * P[:, [k]]
        dist = new
    return (w / w.sum()) @ dist


def observed_score(form_x, form_y, quad_1, quad_2, *, w1=.5, D=1.7):
    """IRT observed-score equating; quad_g = (theta, weights) for population g on the common scale."""
    from core.equating_ctt import equipercentile
    if any(i.model == "nrm" for i in list(form_x) + list(form_y)):
        raise ValueError("NRM için puan eşitleme reddedildi (sıralı olmayan kategoriler)")
    if not 0 <= w1 <= 1:
        raise ValueError("Sentetik ağırlık [0, 1] aralığında olmalı")
    f = w1 * score_distribution(form_x, *quad_1, D) + (1 - w1) * score_distribution(form_x, *quad_2, D)
    g = w1 * score_distribution(form_y, *quad_1, D) + (1 - w1) * score_distribution(form_y, *quad_2, D)
    return dict(score=np.arange(len(f)), fx=f, gy=g, y_equivalent=equipercentile(f, g))


# ---- Simultaneous multiple-form linking (equateMultiple 1.2.0 multiec; Haberman 2009; Battauz 2017)
SIMULTANEOUS = ("mean-mean", "mean-gmean", "irf", "trf")


def gauss_normal(nq=30):
    """Gauss-Hermite nodes and weights for N(0, 1) (statmod::gauss.quad.prob(nq, 'normal'))."""
    x, w = np.polynomial.hermite_e.hermegauss(nq)
    return x, w / w.sum()


def _ols_form_effects(y, item_idx, form_idx, n_items, T, base):
    """lm(y ~ factor(item) + t - 1) with t releveled to base: returns the T form effects (0 at base)."""
    others = [t for t in range(T) if t != base]
    X = np.zeros((len(y), n_items + T - 1))
    X[np.arange(len(y)), item_idx] = 1
    for k, t in enumerate(others):
        X[form_idx == t, n_items + k] = 1
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("Formlar ortak maddelerle tek bir bağlantılı ağ oluşturmuyor")
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    eff = np.zeros(T)
    eff[others] = coef[n_items:]
    return eff


def _ipf(aT, base, eps=1e-7):
    """equateMultiple ipfRcpp: multiple mean-mean A constants from the items x forms slope table (NaN = absent)."""
    delta = ~np.isnan(aT)
    a = np.where(delta, aT, 0.)
    hpi, hpj, cd = a.sum(1), a.sum(0), delta.sum(0)
    bj1 = hpj / cd
    for _ in range(20000):
        ai = hpi / (delta * bj1).sum(1)
        bj2 = hpj / (delta.T * ai).sum(1)
        value = np.max(np.abs(bj2 - bj1))
        bj1 = bj2
        if not value > eps:
            break
    else:
        raise RuntimeError("IPF did not converge")
    return bj2 / bj2[base]


def simultaneous(forms, base=0, method="mean-mean", *, nq=30, D=1.7, at=None, rasch=None):
    """Simultaneous A/B constants placing every form on the base form's scale (theta_base = A theta_t + B).

    forms: list of lists of dichotomous Items (identifier = common item). All forms are linked at once by
    least squares over all common items (moment methods) or by joint minimization over all forms (irf/trf),
    not by composing pairwise links."""
    if method not in SIMULTANEOUS:
        raise ValueError("Eşzamanlı bağlama yöntemi mean-mean, mean-gmean, irf veya trf olmalı")
    T = len(forms)
    if T < 3:
        raise ValueError("Eşzamanlı çoklu form bağlama en az üç form gerektirir")
    if not 0 <= base < T:
        raise ValueError("Referans form geçersiz")
    for f in forms:
        if any(it.model != "drm" for it in f):
            raise ValueError("Eşzamanlı bağlama (equateMultiple) yalnızca iki kategorili (1PL/2PL/3PL) maddeler içindir")
        if len({it.id for it in f}) != len(f):
            raise ValueError("Madde kimlikleri form içinde benzersiz olmalı")
    ids = sorted({it.id for f in forms for it in f})
    pos = {k: i for i, k in enumerate(ids)}
    a, b, c = (np.full((len(ids), T), np.nan) for _ in range(3))
    for t, f in enumerate(forms):
        for it in f:
            a[pos[it.id], t], b[pos[it.id], t], c[pos[it.id], t] = it.p
    shared = (~np.isnan(b)).sum(1) >= 2
    adj = np.zeros((T, T), bool)
    for row in ~np.isnan(b[shared]):
        adj |= np.outer(row, row)
    seen, stack = {base}, [base]
    while stack:
        u = stack.pop()
        for v in np.flatnonzero(adj[u]):
            if v not in seen:
                seen.add(v); stack.append(v)
    if len(seen) < T:
        raise ValueError("Formlar ortak maddelerle tek bir bağlantılı ağ oluşturmuyor")
    # The R 1PL reference uses a common 1/D slope. An explicitly free
    # model must never become Rasch merely because slopes nearly agree.
    unit = bool(np.ptp(a[~np.isnan(a)]) == 0 and np.all(np.nan_to_num(c) == 0))
    if rasch is None:
        rasch = unit and a[~np.isnan(a)][0] in (1., 1. / D)
    if rasch and not unit:
        raise ValueError("Rasch: a = 1, c = 0")
    if method in ("mean-mean", "mean-gmean"):
        m = ~np.isnan(b)
        ii, tt = np.nonzero(m)
        if rasch:
            A = np.ones(T)
        elif method == "mean-gmean":
            A = np.exp(_ols_form_effects(np.log(a[ii, tt]), ii, tt, len(ids), T, base))
        else:
            A = _ipf(a, base)
        B = -_ols_form_effects(b[ii, tt] * A[tt], ii, tt, len(ids), T, base)
        objective = None
    else:
        from scipy.optimize import least_squares
        a_r, b_r, c_r = a[shared], b[shared], np.nan_to_num(c[shared])
        th, wt = gauss_normal(nq)
        sw = np.sqrt(.5 * wt)
        others = [t for t in range(T) if t != base]

        def unpack(par):
            A, B = np.ones(T), np.zeros(T)
            if not rasch:
                A[others] = par[:T - 1]
            B[others] = par[T - 1:]
            return A, B

        def P(aa, bb, cc):
            return cc + (1 - cc) / (1 + np.exp(-D * aa * (th[:, None] - bb)))

        def resid(par):
            A, B = unpack(par)
            bj = np.nanmean(b_r * A + B, 1)
            aj = np.nanmean(a_r / A, 1)
            out = []
            for t in range(T):
                pres = ~np.isnan(b_r[:, t])
                Pt = P(a_r[pres, t], b_r[pres, t], c_r[pres, t])
                Ps = P(aj[pres] * A[t], (bj[pres] - B[t]) / A[t], c_r[pres, t])
                out.append((sw[:, None] * (Pt - Ps)).ravel() if method == "irf" else sw * (Pt.sum(1) - Ps.sum(1)))
            return np.concatenate(out)

        if at is not None:  # objective at externally supplied constants (diagnostic only)
            A0, B0 = map(np.asarray, at)
            x0 = np.r_[[A0[t] for t in others], [B0[t] for t in others]] if not rasch else np.r_[np.ones(T - 1), [B0[t] for t in others]]
            return float(np.sum(resid(x0) ** 2))
        res = least_squares(resid, np.r_[np.ones(T - 1), np.zeros(T - 1)], xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
        if not res.success or not np.isfinite(res.fun).all():
            raise RuntimeError("Simultaneous linking did not converge")
        A, B = unpack(res.x)
        objective = float(np.sum(res.fun ** 2))
    if not np.isfinite([A, B]).all() or (A <= 0).any():
        raise ValueError("Invalid simultaneous scale")
    return dict(method=method, base=base, A=A, B=B, rasch=rasch, objective=objective,
                n_common=int(shared.sum()), D=D)
