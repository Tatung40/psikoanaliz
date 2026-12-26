"""MLE existence for GRM, PCM, GPCM, RSM and NRM, and the WLE mode check for all of them except GRM. Items known.

PCM, GPCM and RSM are nominal models with slopes a_j k, so core.irt_nominal_modes applies unchanged. GRM has a strictly
concave log-likelihood and its own cancellation-free score. Diagnostic only: production scores and refusals do not change.
Proofs: validation/person_modes/README.md
"""
import math
import numpy as np
from scipy.special import expit
from core.irt_nominal_modes import BOUNDS, KKT_TOL, _items, certify_wle, nominal_mle, wle_objective

VERSION = "person-modes-1"
AGREEMENT = 1e-3        # the existing score agreement limit of tests/test_polytomous_person_methods.py
DIFFERS = "Raporlanan puan gerçek MLE değildir"
ORDINAL = ("PCM", "GPCM", "RSM")
MLE_TEXT = {"finite": "Sonlu ve tek", "outside_bounds": "Sonlu; arama sınırı dışında", "supremum_at_-inf": "Sonlu MLE yok (−∞)",
            "supremum_at_+inf": "Sonlu MLE yok (+∞)", "nonidentifiable": "Tanımlanamaz", "no_response": "Yanıt yok",
            "unresolved": "Çözülemedi"}
WLE_TEXT = {"certified": "Tek en büyük değer doğrulandı", "higher_value": "Daha yüksek bir değer var", "boundary": "Arama sınırında",
            "tied_or_unresolved": "Eşit veya ayırt edilemeyen değerler", "not_stationary": "Durağan nokta değil",
            "not_a_maximum": "En büyük değer değil", "no_information": "Bilgi yok"}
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


def graded_mle(slopes, thresholds, categories, responses, bounds=BOUNDS):
    a, C, x = np.asarray(slopes, float), np.asarray(categories, int), np.asarray(responses, float)
    out = dict(theta=np.nan, SE=np.nan, status="no_response", score=np.nan)
    pick = np.flatnonzero(~np.isnan(x))
    if not len(pick):
        return out
    k = x[pick].astype(int); top = C[pick] - 1; a = a[pick]; b = [np.asarray(thresholds[j], float)[:C[j] - 1] for j in pick]
    if (a <= 0).any() or any(np.any(np.diff(v) <= 0) or not np.isfinite(v).all() for v in b) or np.any((k != x[pick]) | (k < 0) | (k > top)):
        raise ValueError("Positive slopes, increasing thresholds and valid category codes are required.")
    if (k == 0).all():
        return out | dict(status="supremum_at_-inf")
    if (k == top).all():
        return out | dict(status="supremum_at_+inf")
    # score = sum a s(-a(t - lower threshold)) - sum a s(a(t - upper threshold)), s logistic, one term per finite threshold
    low, high = np.flatnonzero(k > 0), np.flatnonzero(k < top)
    slope = np.r_[a[low], a[high]]; sign = np.r_[np.ones(len(low)), -np.ones(len(high))]
    cut = np.r_[[b[j][k[j] - 1] for j in low], [b[j][k[j]] for j in high]]

    def score(t):
        v = -sign * slope * (t - cut); tail = expit(-abs(v)); up = v > 0       # s(v) = 1 - s(-v): whole slopes are summed exactly
        g = math.fsum((sign * slope)[up]) + math.fsum(sign * slope * np.where(up, -tail, tail))
        return g, float((slope ** 2 * tail * expit(abs(v))).sum())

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
    g, h = score(t); info = 0.
    for s, v in zip(a, b):                                  # expected information: sum_k P_k (d log P_k / dt)^2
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
    if method not in ("MLE", "WLE") or (model == "GRM" and method == "WLE"):
        raise ValueError("Bu model ve yöntem için kişi çözümü tanılaması yok.")
    if responses is None:                                   # native RSM fit: observed rows, or all uploaded rows
        x = np.where(source["obs"], source["x"], np.nan); kept = np.asarray(source.get("kept_rows", np.ones(len(x), bool)), bool)
        if len(people) != len(x):
            full = np.full((len(kept), x.shape[1]), np.nan); full[kept] = x; x = full
    else:
        x = np.asarray(responses, float)
    if len(people) != len(x) or x.shape[1] != len(C):
        raise ValueError("Yanıt matrisi ve madde sırası uyuşmuyor.")
    A, B = (slopes, places) if model == "NRM" else nominal_form(slopes, places, C) if model != "GRM" else (None, None)
    if method == "MLE":
        solve = (lambda r: graded_mle(slopes, places, C, r, bounds)) if model == "GRM" else (lambda r: nominal_mle(A, B, r, bounds))
    else:
        solve = lambda r: certified_wle(A, B, r, bounds)
    patterns, where = np.unique(x, axis=0, return_inverse=True)
    found = [solve(r) for r in patterns]; where = np.ravel(where); pull = lambda key: [found[i][key] for i in where]
    theta = people["WLE θ" if "WLE θ" in people else "Yetenek (θ)"].to_numpy(float); seen = {}; check = []
    if method == "MLE":
        # The library floors category probabilities, so a very improbable pattern can stop it at a false maximum.
        off = np.abs(theta - np.array(pull("theta"))) > AGREEMENT
        text = [DIFFERS if d else MLE_TEXT[v] for v, d in zip(pull("status"), off)]
        return people.assign(**dict(zip(MLE_COLUMNS, (text, pull("theta"), pull("SE")))))
    for r, i, t in zip(x, where, theta):
        if (i, repr(t)) not in seen:
            seen[i, repr(t)] = WLE_TEXT[certify_wle(A, B, r, t, bounds)["status"]] if np.isfinite(t) else "Puan yok"
        check.append(seen[i, repr(t)])
    return people.assign(**dict(zip(WLE_COLUMNS, (check, pull("theta"), pull("SE"), pull("location_error")))))
