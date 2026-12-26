"""Exact MLE, MAP and WLE for GRM, PCM, GPCM, RSM and NRM without the library probability floor. Items known.

PCM, GPCM and RSM are nominal models with slopes a_j k, so core.irt_nominal_modes applies unchanged. GRM has a strictly
concave log-likelihood and its own cancellation-free score. Production uses without_floor; attach is the optional diagnosis.
Proofs: validation/person_modes/README.md
"""
import math
import numpy as np
from scipy.special import expit, logsumexp
from core.irt_nominal_modes import BOUNDS, KKT_TOL, _items, certify_wle, nominal_mle, wle_objective

VERSION = "person-modes-1"
AGREEMENT = 1e-3        # the existing score agreement limit of tests/test_polytomous_person_methods.py
DIFFERS = "Raporlanan puan kesin çözümden farklı"
ORDINAL = ("PCM", "GPCM", "RSM")
MLE_TEXT = {"finite": "Sonlu ve tek", "outside_bounds": "Sonlu; arama sınırı dışında", "supremum_at_-inf": "Sonlu MLE yok (−∞)",
            "supremum_at_+inf": "Sonlu MLE yok (+∞)", "nonidentifiable": "Tanımlanamaz", "no_response": "Yanıt yok",
            "unresolved": "Çözülemedi"}
MAP_TEXT = {"finite": "Tek en büyük değer doğrulandı", "outside_bounds": "Sonlu; arama sınırı dışında"}
WLE_TEXT = {"highest": "En yüksek değer (1e-6 içinde) doğrulandı", "certified": "Tek en büyük değer doğrulandı", "higher_value": "Daha yüksek bir değer var", "boundary": "Arama sınırında",
            "tied_or_unresolved": "Eşit veya ayırt edilemeyen değerler", "not_stationary": "Durağan nokta değil",
            "not_a_maximum": "En büyük değer değil", "no_information": "Bilgi yok"}
MAP_COLUMNS = ("MAP denetimi", "MAP θ (kesin)", "MAP SS (kesin)")
MLE_COLUMNS = ("MLE sınıfı", "MLE θ (sınırsız)", "MLE SH (sınırsız)")
WLE_COLUMNS = ("WLE mod denetimi", "WLE θ (doğrulanmış)", "WLE SH (doğrulanmış)", "WLE konum hatası sınırı")


def nominal_form(slopes, steps, categories):
    """Slopes a_j k and intercepts -a_j sum_{s<=k} b_js. A shorter item splits its top category into equal copies, which
    changes its log-likelihood by a constant only."""
    a = np.asarray(slopes, float); C = np.asarray(categories, int); K = C.max()
    A, B = np.empty((2, len(C), K))
    for j, c in enumerate(C):
        k = np.minimum(np.arange(K), c - 1)
        A[j] = a[j] * k; B[j] = -a[j] * np.r_[0., np.cumsum(np.asarray(steps[j], float)[:c - 1])][k]
        B[j, c - 1:] -= np.log(K - c + 1)
    return A, B


def graded_mle(slopes, thresholds, categories, responses, bounds=BOUNDS, prior=0.):
    a, C, x = np.asarray(slopes, float), np.asarray(categories, int), np.asarray(responses, float)
    out = dict(theta=np.nan, SE=np.nan, status="no_response", score=np.nan)
    pick = np.flatnonzero(~np.isnan(x))
    if not len(pick):
        return out
    k = x[pick].astype(int); top = C[pick] - 1; a = a[pick]; b = [np.asarray(thresholds[j], float)[:C[j] - 1] for j in pick]
    if (a <= 0).any() or any(np.any(np.diff(v) <= 0) or not np.isfinite(v).all() for v in b) or np.any((k != x[pick]) | (k < 0) | (k > top)):
        raise ValueError("Positive slopes, increasing thresholds and valid category codes are required.")
    if not prior and (k == 0).all():
        return out | dict(status="supremum_at_-inf")
    if not prior and (k == top).all():
        return out | dict(status="supremum_at_+inf")
    # score = sum a s(-a(t - lower threshold)) - sum a s(a(t - upper threshold)), s logistic, one term per finite threshold
    low, high = np.flatnonzero(k > 0), np.flatnonzero(k < top)
    slope = np.r_[a[low], a[high]]; sign = np.r_[np.ones(len(low)), -np.ones(len(high))]
    cut = np.r_[[b[j][k[j] - 1] for j in low], [b[j][k[j]] for j in high]]

    def score(t):
        v = -sign * slope * (t - cut); tail = expit(-abs(v)); up = v > 0       # s(v) = 1 - s(-v): whole slopes are summed exactly
        g = math.fsum((sign * slope)[up]) + math.fsum(sign * slope * np.where(up, -tail, tail))
        return g - prior * t, float((slope ** 2 * tail * expit(abs(v))).sum()) + prior

    lo, hi = -1., 1.
    while score(lo)[0] <= 0 and lo > -2. ** 60: lo *= 2
    while score(hi)[0] >= 0 and hi < 2. ** 60: hi *= 2
    if not score(lo)[0] > 0 > score(hi)[0]:
        return out | dict(status="unresolved")
    t = 0.
    for _ in range(300):
        g, h = score(t)
        lo, hi = (t, hi) if g > 0 else (lo, t)
        step = t + g / h if h > 0 else np.inf
        new = step if lo < step < hi else .5 * (lo + hi)
        if g == 0 or abs(new - t) <= 4e-16 * max(1., abs(t)):
            break
        t = new
    g, h = score(t); info = prior and h                     # MAP: observed curvature of the log posterior
    for s, v in zip(a, b) if not prior else ():                                  # expected information: sum_k P_k (d log P_k / dt)^2
        u = s * (t - v); F, Q = np.r_[1., expit(u), 0.], np.r_[0., expit(-u), 1.]
        P = F[:-1] * Q[1:] * np.r_[1., -np.expm1(-s * np.diff(v)), 1.]
        info += s * s * float((P * (Q[:-1] - F[1:]) ** 2).sum())
    if not (min(h, info) > 1e-290 and np.isfinite(info) and abs(g) <= KKT_TOL):
        return out | dict(status="unresolved")
    return dict(theta=t, SE=info ** -.5, status="finite" if bounds[0] < t < bounds[1] else "outside_bounds", score=g)


def certified_wle(slopes, intercepts, responses, bounds=BOUNDS):
    """Highest interior maximum of log L + log(I)/2 on a grid, polished, and returned only if certify_wle proves it unique."""
    none = dict(theta=np.nan, SE=np.nan, status="boundary", location_error=np.nan)
    a, b, k, raw = _items(slopes, intercepts, responses)
    if not len(k) or not (np.ptp(raw, axis=1) > 0).any():
        return none | dict(status="no_information")
    grid = np.linspace(*bounds, 601); i = int(np.argmax(wle_objective(a, b, k, grid)[0]))
    if i in (0, len(grid) - 1):
        return none
    lo, hi, t = grid[i - 1], grid[i + 1], grid[i]
    for _ in range(80):
        _, g, h = (float(v[0]) for v in wle_objective(a, b, k, t))
        lo, hi = (t, hi) if g > 0 else (lo, t)
        step = t - g / h if h < 0 else np.inf
        new = step if lo < step < hi else .5 * (lo + hi)
        if g == 0 or abs(new - t) <= 4e-16 * max(1., abs(t)):
            break
        t = new
    q = certify_wle(slopes, intercepts, responses, t, bounds)
    if q["status"] != "certified":
        return none | dict(status=q["status"])
    z = a * t + b; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    info = float((p * (a - (p * a).sum(1, keepdims=True)) ** 2).sum())
    return dict(theta=t, SE=info ** -.5, status="certified", location_error=q["location_error"])


def _nothing_higher(f, theta, bounds, curvature, cells=512):
    """True when f <= f(theta) + 1e-6 on the domain, given f'' >= -curvature: on a cell of width h, f is at most its larger end value
    plus curvature h^2/8. A GRM item with fewer categories is the limit of one whose extra thresholds go to infinity, so the bound of
    core.irt_wle_guard holds for it too."""
    left = np.linspace(*bounds, cells + 1)[:-1]; h = (bounds[1] - bounds[0]) / cells; target = f(theta)[0] + 1e-6
    for _ in range(30):
        top = np.maximum(f(left), f(left + h))
        if not np.isfinite(top).all() or top.max() > target:
            return False
        left = left[top + curvature * h * h / 8 > target]
        if not len(left):
            return True
        if len(left) > 20000:
            return False
        h /= 2; left = np.r_[left, left + h]
    return False


def graded_wle(slopes, thresholds, responses, bounds=BOUNDS):
    """GRM maximum of log L + log(I)/2, the registered objective. The existing curvature bound of core.irt_wle_guard shows that
    nothing in the domain is higher by more than 1e-6; uniqueness of the location is not claimed."""
    from core.irt_wle_guard import _screen
    a, b, x = np.asarray(slopes, float), np.asarray(thresholds, float), np.asarray(responses, float)
    none = dict(theta=np.nan, SE=np.nan, status="no_information", location_error=np.nan)
    ok = ~np.isnan(x)
    if not ok.any():
        return none
    a, b, k = a[ok], b[ok], x[ok].astype(int); i = np.arange(len(a)); padded = not np.isfinite(b).all()
    step = np.full((len(a), b.shape[1] - 1), np.inf); inner = np.isfinite(b[:, 1:]); step[inner] = (b[:, 1:][inner] - b[:, :-1][inner])

    def parts(t):                                           # g = d log P / (a dt), w = F(1-F), s = -dg / (a dt)
        z = a[:, None] * (np.atleast_1d(t)[:, None, None] - b); one, nil = np.ones(z.shape[:2] + (1,)), np.zeros(z.shape[:2] + (1,))
        F, Q = np.concatenate([one, expit(z), nil], 2), np.concatenate([nil, expit(-z), one], 2)
        P = F[..., :-1] * Q[..., 1:]; P[..., 1:-1] *= -np.expm1(-a[:, None] * step)
        g = Q[..., :-1] - F[..., 1:]; w = F * Q; v = w * (Q - F); s = w[..., :-1] + w[..., 1:]
        info = (a ** 2 * (P * s).sum(2)).sum(1); slope = (a ** 3 * (P * (g * s + v[..., :-1] + v[..., 1:])).sum(2)).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(P[:, i, k]).sum(1) + .5 * np.log(info), (a * g[:, i, k]).sum(1) + .5 * slope / info, info

    grid = np.linspace(*bounds, 601); f = parts(grid)[0]; n = int(np.argmax(f)) if np.isfinite(f).any() else 0
    if n in (0, len(grid) - 1):
        return none | dict(status="boundary")
    lo, hi = grid[n - 1], grid[n + 1]
    for _ in range(60):
        t = .5 * (lo + hi); lo, hi = (t, hi) if parts(t)[1][0] > 0 else (lo, t)
    _, g, info = (float(v[0]) for v in parts(t))
    if abs(g) > KKT_TOL or not info > 1e-290:
        return none | dict(status="not_stationary")
    if padded:
        if not _nothing_higher(lambda s: parts(s)[0], t, bounds, .5 * (a @ a) + .75 * a.max() ** 2):
            return none | dict(status="tied_or_unresolved")
    elif tuple(bounds) != BOUNDS or not _screen("GRM", dict(discrimination=a, thresholds=b), x[ok][None], np.array([t]), "WLE")[0]:
        return none | dict(status="tied_or_unresolved")
    return dict(theta=t, SE=info ** -.5, status="highest", location_error=np.nan)


def solver(model, slopes, places, C, bounds, method, prior=0.):
    """One exact solver per row for the registered objective, in the log domain and without a probability floor."""
    if model == "GRM":
        if method == "WLE":
            b = np.array([np.r_[np.asarray(row, float)[:c - 1], np.full(max(C) - c, np.inf)] for row, c in zip(places, C)])
            return lambda r: graded_wle(slopes, b, r, bounds)
        return lambda r: graded_mle(slopes, places, C, r, bounds, prior)
    A, B = (slopes, places) if model == "NRM" else nominal_form(slopes, places, C)
    return (lambda r: certified_wle(A, B, r, bounds)) if method == "WLE" else (lambda r: nominal_mle(A, B, r, bounds, prior))


def exact_log_likelihood(model, slopes, places, C, x, theta):
    from core.irt_masked_total import category_log_probabilities
    if model == "NRM":
        z = np.asarray(theta)[:, None, None] * slopes + places; logs = np.moveaxis(z - logsumexp(z, axis=2, keepdims=True), 1, 0)
    else:
        logs = category_log_probabilities("GRM" if model == "GRM" else "GPCM", slopes, places, C, theta)
    rows = np.arange(len(x)); seen = np.isfinite(x); code = np.where(seen, x, 0).astype(int)
    return sum(np.where(seen[:, j], lp[rows, code[:, j]], 0.) for j, lp in enumerate(logs))


def without_floor(outcome, x, theta, method):
    """Exact solutions for the rows whose library log-likelihood differs from the exact one by more than the 1e-8 limit of the
    RSM page and, for WLE, for the rows where a grid point is higher than the reported score (a lower local maximum)."""
    model, slopes, places, C, bounds = _parameters(outcome)
    at = np.where(np.isfinite(theta), theta, 0.)
    library = np.asarray(outcome.fit.model.log_likelihood(x, at[:, None]), float)
    exact = exact_log_likelihood(model, slopes, places, C, x, at); wrong = ~(abs(exact - library) <= 1e-8)
    if method == "WLE":
        seen = np.isfinite(x); info = lambda v: np.stack([np.asarray(outcome.fit.model.information(v[:, None], item_idx=j), float).ravel()
                                                          for j in range(x.shape[1])], 1)
        grid = np.linspace(*bounds, 241); I = info(grid); best = np.full(len(x), -np.inf)
        with np.errstate(divide="ignore"):
            for t, row in zip(grid, I):
                best = np.fmax(best, exact_log_likelihood(model, slopes, places, C, x, np.full(len(x), t)) + .5 * np.log(seen @ row))
            wrong |= best > exact + .5 * np.log((info(at) * seen).sum(1)) + 1e-6
    rows = np.flatnonzero(wrong)
    solve = solver(model, slopes, places, C, bounds, method, float(method == "MAP"))
    return {int(i): solve(x[i]) for i in rows}


def _parameters(source):
    """Model name, slopes, step or threshold rows, category counts and the registered search domain."""
    if isinstance(source, dict):                            # native RSM fit: theta stays on its free-sigma scale
        steps = np.asarray(source["steps"], float)
        return "RSM", np.ones(len(steps)), steps, np.full(len(steps), int(source["C"])), (-10., 10.)
    obj = source.fit.model; par = obj.parameters; C = np.asarray(obj._n_categories)
    if source.model == "NRM":
        return "NRM", np.asarray(par["slopes"], float), np.asarray(par["intercepts"], float), C, BOUNDS
    slopes = np.ones(len(C)) if source.model == "PCM" else np.asarray(par["discrimination"], float).ravel()
    return source.model, slopes, np.asarray(par["thresholds" if source.model == "GRM" else "steps"], float), C, BOUNDS


def attach(people, source, responses, method):
    """Production scores, unchanged, plus the MLE class with the unbounded root, or a check of the reported WLE with the
    certified maximiser. The added SEs use the Fisher information at known items, as the production SEs do."""
    model, slopes, places, C, bounds = _parameters(source)
    if method not in ("MLE", "MAP", "WLE"):
        raise ValueError("Bu model ve yöntem için kişi çözümü tanılaması yok.")
    if responses is None:                                   # native RSM fit: observed rows, or all uploaded rows
        x = np.where(source["obs"], source["x"], np.nan); kept = np.asarray(source.get("kept_rows", np.ones(len(x), bool)), bool)
        if len(people) != len(x):
            full = np.full((len(kept), x.shape[1]), np.nan); full[kept] = x; x = full
    else:
        x = np.asarray(responses, float)
    if len(people) != len(x) or x.shape[1] != len(C):
        raise ValueError("Yanıt matrisi ve madde sırası uyuşmuyor.")
    prior = 0. if method != "MAP" else float(source["sd"]) ** -2 if isinstance(source, dict) else 1.
    solve = solver(model, slopes, places, C, bounds, method, prior)
    patterns, where = np.unique(x, axis=0, return_inverse=True)
    found = [solve(r) for r in patterns]; where = np.ravel(where); pull = lambda key: [found[i][key] for i in where]
    theta = people["WLE θ" if "WLE θ" in people else "Yetenek (θ)"].to_numpy(float); seen = {}; check = []
    off = np.abs(theta - np.array(pull("theta"))) > AGREEMENT
    if method != "WLE":
        names, words = (MLE_COLUMNS, MLE_TEXT) if method == "MLE" else (MAP_COLUMNS, MLE_TEXT | MAP_TEXT)
        text = [DIFFERS if d else words[v] for v, d in zip(pull("status"), off)]
        return people.assign(**dict(zip(names, (text, pull("theta"), pull("SE")))))
    if model == "GRM":
        text = ["Puan yok" if not np.isfinite(t) else DIFFERS if d else WLE_TEXT[v] for v, d, t in zip(pull("status"), off, theta)]
        return people.assign(**dict(zip(WLE_COLUMNS, (text, pull("theta"), pull("SE"), pull("location_error")))))
    A, B = (slopes, places) if model == "NRM" else nominal_form(slopes, places, C)
    for r, i, t in zip(x, where, theta):
        if (i, repr(t)) not in seen:
            seen[i, repr(t)] = WLE_TEXT[certify_wle(A, B, r, t, bounds)["status"]] if np.isfinite(t) else "Puan yok"
        check.append(seen[i, repr(t)])
    return people.assign(**dict(zip(WLE_COLUMNS, (check, pull("theta"), pull("SE"), pull("location_error")))))
