"""Exact 1PL-4PL person objectives without a probability floor, and a finite-domain proof of the highest mode.

P = c + (d-c) s(z), z = a(t-b), s logistic. With u = log(d/c) and v = log((1-d)/(1-c)):
(log P)' = a[s(z+u)-s(z)], (log Q)' = a[s(z+v)-s(z)], and (log I_j)' = a[2-2s(z)-s(z+u)-s(z+v)], which is decreasing.
Objectives are the registered ones on [-6, 6]: log L (MLE), log L - t^2/2 (MAP), log L + log(I)/2 (WLE).
For 3PL and 4PL this WLE is not Warm's J/(2I) estimator, which differs unless c = 0 and d = 1.

Proof. With -f'' <= M, f is at most its chord plus M h^2/8 on a cell of width h. A cell is excluded when that is below
the candidate by more than MARGIN. Every other cell must have f'' < 0, shown by f''(middle) + K h/2 < 0 with |f'''| <= K.
Such cells apart from the candidate's interval are refined until excluded. If one interval remains, the candidate is the only maximum and everything outside is lower by MARGIN.
MLE and MAP with every c = 0 and d = 1 need no cells: f is strictly concave, so a stationary point is the only maximum.
This is a floating point proof on the stated domain, not a statement about the tails or about coverage."""
import numpy as np
import pandas as pd
from scipy.special import expit, log_expit

DOMAIN, MARGIN, STEP = (-6., 6.), 1e-6, 1 / 64
FINITE, BOUNDARY, TIED, FLAT, EMPTY, FAILED = "finite", "boundary", "several_maxima", "unresolved", "no_information", "numerical_failure"


def chart(outcome):
    """a, b, c, d of the calibrated items."""
    p = outcome.fit.model.parameters; b = np.asarray(p["difficulty"], float).ravel(); one = np.ones(len(b))
    return tuple(np.broadcast_to(np.asarray(p.get(k, v), float).ravel(), b.shape)
                 for k, v in (("discrimination", one), ("difficulty", b), ("guessing", 0 * one), ("upper", one)))


def _gap(z, s):                                             # logistic(z+s) - logistic(z) without cancellation
    return np.where(s >= 0, expit(z + s) * expit(-z), -expit(z) * expit(-z - s)) * -np.expm1(-abs(s))


def kernel(items, theta, need=2):
    """log P, log Q, log I per item at each theta, then their first and second derivatives."""
    a, b, c, d = items; z = a * (np.asarray(theta, float)[:, None] - b)
    with np.errstate(divide="ignore"):
        lc, ld, lq, lu = np.log(c), np.log(d), np.log1p(-c), np.log1p(-d); size = 2 * np.log(abs(a) * (d - c))
    lo, hi = log_expit(-z), log_expit(z); P, Q = np.logaddexp(lc + lo, ld + hi), np.logaddexp(lq + lo, lu + hi)
    out = [(P, Q, size + 2 * (lo + hi) - P - Q)]
    if need:
        u, v = ld - lc, lu - lq; s, su, sv = expit(z), expit(z + u), expit(z + v); gu, gv = _gap(z, u), _gap(z, v)
        out.append((a * gu, a * gv, a * (expit(-z) - s + expit(-z - u) - sv)))
        w = [q * expit(-y) for q, y in ((s, z), (su, z + u), (sv, z + v))]
        out.append((a * a * gu * (expit(-z - u) - s), a * a * gv * (expit(-z - v) - s), -a * a * (2 * w[0] + w[1] + w[2])))
    return out


def objective(items, x, theta, method, need=2):
    """f, f', f'' of the registered objective and the expected information, for one theta per row of x."""
    seen = np.isfinite(x); right = seen & (x == 1); K = kernel(items, theta, need); t = np.asarray(theta, float)
    f = [np.where(right, k[0], np.where(seen, k[1], 0.)).sum(1) for k in K]
    L = np.where(seen, K[0][2], -np.inf); top = L.max(1); scale = np.where(np.isfinite(top), top, 0.)
    w = np.exp(L - scale[:, None]); total = w.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logI = scale + np.log(total)
        if method == "WLE":
            f[0] = f[0] + .5 * logI
            if need:
                w = w / total[:, None]; m = (w * K[1][2]).sum(1)
                f[1] = f[1] + .5 * m; f[2] = f[2] + .5 * ((w * K[2][2]).sum(1) + (w * (K[1][2] - m[:, None]) ** 2).sum(1))
    if method == "MAP":
        f = [f[0] - .5 * t * t] + ([f[1] - t, f[2] - 1.] if need else [])
    return f, logI


def _bounds(items, seen, method):
    a = abs(items[0]) * seen; top = a.max(1); wle = method == "WLE"
    return ((a ** 2).sum(1) / 4 + (method == "MAP") + wle * top ** 2 / 2,
            (a ** 3).sum(1) / (3 * np.sqrt(3)) + wle * (2 / (3 * np.sqrt(3)) + 3 + 32 / (3 * np.sqrt(3))) * top ** 3 / 2)


def solve(items, x, method):
    """theta, SE, score, status for every row. Rows are independent; only a proved unique interior maximum is returned."""
    x = np.asarray(x, float); n = len(x); seen = np.isfinite(x); grid = np.arange(DOMAIN[0], DOMAIN[1] + STEP / 2, STEP)
    theta, se, score = (np.full(n, np.nan) for _ in range(3)); status = np.full(n, FAILED, object)
    P, Q, L = kernel(items, grid, 0)[0]; f = (x == 1) @ P.T + (x == 0) @ Q.T
    if method == "MAP":
        f = f - .5 * grid ** 2
    if method == "WLE":
        with np.errstate(divide="ignore"):
            f = f + .5 * np.log(seen @ np.exp(L).T)
    empty = ~((items[0] != 0) & seen).any(1); status[empty] = EMPTY
    M, K = _bounds(items, seen, method); live = np.isfinite(f[:, 1:-1]).all(1) & ~empty; f = np.where(np.isnan(f), -np.inf, f)
    # Refine every grid peak that could be the highest, by bisection on the exact derivative.
    peak = np.zeros_like(f, bool); peak[:, 1:-1] = (f[:, 1:-1] >= f[:, :-2]) & (f[:, 1:-1] >= f[:, 2:])
    row, cell = np.nonzero(peak & live[:, None] & (f >= (f.max(1) - M * STEP ** 2 / 8 - MARGIN)[:, None]))
    lo, hi = grid[cell - 1] if len(cell) else np.empty(0), grid[cell + 1] if len(cell) else np.empty(0)
    for _ in range(50):
        t = .5 * (lo + hi); g = objective(items, x[row], t, method)[0][1]; lo, hi = np.where(g > 0, t, lo), np.where(g > 0, hi, t)
    value = objective(items, x[row], t, method, 0)[0][0] if len(row) else np.empty(0)
    best, at = np.full(n, -np.inf), np.full(n, np.nan)
    for i in np.argsort(value):
        best[row[i]], at[row[i]] = value[i], t[i]
    edge = live & (np.maximum(f[:, 0], f[:, -1]) >= best - MARGIN) ; status[edge] = BOUNDARY
    todo = live & ~edge & np.isfinite(at)
    concave = todo & (method != "WLE") & ~(seen & ((items[2] > 0) | (items[3] < 1))).any(1)
    # Proof: exclude cells by the chord bound, or show that they are strictly concave.
    row, cell = np.nonzero((todo & ~concave)[:, None] & (np.maximum(f[:, :-1], f[:, 1:]) + (M * STEP ** 2 / 8)[:, None] >= (best - MARGIN)[:, None]))
    bad = np.zeros(n, bool)

    def refine(row, left, fl, fr, h, accept):
        """Halve the cells until each is excluded or, if accept, shown strictly concave. Returns the concave cells and marks bad rows."""
        kept = [(np.empty(0, int), np.empty(0), np.empty(0))]
        for _ in range(18):
            if not len(row):
                break
            mid = left + h / 2; F, _ = objective(items, x[row], mid, method); curved = accept & (F[2] + K[row] * h / 2 < 0)
            kept.append((row[curved], left[curved], h[curved])); bad[row[~np.isfinite(F[0]) | (F[0] > best[row] + 1e-9)]] = True
            keep = ~curved & ~bad[row]; r, l, w = row[keep], left[keep], h[keep] / 2; m = F[0][keep]
            row, left, h, fl, fr = np.r_[r, r], np.r_[l, l + w], np.r_[w, w], np.r_[fl[keep], m], np.r_[m, fr[keep]]
            use = np.maximum(fl, fr) + M[row] * h * h / 8 >= best[row] - MARGIN
            bad[np.bincount(row[use], minlength=n) > 512] = True; use &= ~bad[row]
            row, left, h, fl, fr = (v[use] for v in (row, left, h, fl, fr))
        bad[row] = True
        return (np.concatenate(v) for v in zip(*kept))

    r, l, w = refine(row, grid[cell], f[row, cell], f[row, cell + 1], np.full(len(row), STEP), True); status[todo & bad] = FLAT
    o = np.lexsort((l, r)); r, l, w = r[o], l[o], w[o]; part = np.cumsum(np.r_[True, (r[1:] != r[:-1]) | (l[1:] > (l + w)[:-1] + 1e-12)][:len(r)])
    home = np.zeros(n, int); own = (l <= at[r]) & (at[r] <= l + w); home[r[own]] = part[own]
    # Concave cells apart from the candidate's interval must be excluded too; what survives is a second maximum within MARGIN.
    far = (part != home[r]) & ~bad[r]; r, l, w = r[far], l[far], w[far]; before = bad.copy()
    list(refine(r, l, objective(items, x[r], l, method, 0)[0][0], objective(items, x[r], l + w, method, 0)[0][0], w, False))
    status[todo & bad & ~before] = TIED; good = np.flatnonzero(todo & ~bad)
    if len(good):
        F, logI = objective(items, x[good], at[good], method); ok = (abs(F[1]) <= 1e-5) & (F[2] < 0) & np.isfinite(logI)
        status[good] = np.where(ok, FINITE, FAILED); g = good[ok]; theta[g], score[g] = at[g], F[1][ok]
        se[g] = (-F[2][ok]) ** -.5 if method == "MAP" else np.exp(-.5 * logI[ok])
    return theta, se, score, status


NOTES = {BOUNDARY: "En yüksek değer arama sınırında; puan bastırıldı", TIED: "Birden çok en yüksek değer; puan bastırıldı",
         FLAT: "Tek en yüksek değer kanıtlanamadı; puan bastırıldı", EMPTY: "Yanıtlar yetenek hakkında bilgi taşımıyor; puan bastırıldı",
         FAILED: "Sonlu kestirim/belirsizlik doğrulanamadı"}
DONE, AGREE, SE_AGREE = "Hesaplandı; madde kestirimlerine koşullu (kesin olabilirlikle)", 1e-5, 1e-4


def verified(frame, outcome, x, method):
    """Keep a library score bit for bit when it is the proved maximum, otherwise replace or withhold it.

    Kept: objective within MARGIN, exact score within 1e-5 (the registered stationarity gate) and SE within SE_AGREE (relative)."""
    frame = frame.copy(); x = np.asarray(x, float); items = chart(outcome); cut = DOMAIN[1] - 1e-4
    rows = np.flatnonzero(np.isfinite(x).any(1)); extreme = np.zeros(len(x), bool)
    if method == "MLE":                                     # no finite MLE; the registered refusal stays
        extreme = frame["Durum"].str.startswith("Uç").to_numpy(); rows = rows[~extreme[rows]]
    patterns, where = np.unique(np.where(np.isfinite(x[rows]), x[rows], -1).astype(np.int8), axis=0, return_inverse=True)
    parts = [solve(items, np.where(p < 0, np.nan, p), method) for p in np.array_split(patterns, len(patterns) // 1024 + 1)] if len(rows) else []
    if not parts:
        return frame
    theta, se, score, status = (np.concatenate(v)[where.ravel()] for v in zip(*parts))
    status = np.where((status == FINITE) & (abs(np.nan_to_num(theta)) >= cut), BOUNDARY, status)
    old, sd = (frame[c].to_numpy(float)[rows] for c in ("Yetenek (θ)", "SH (θ)")); shown = np.isfinite(old); at = np.where(shown, old, 0.)
    F, _ = objective(items, x[rows], at, method); G, _ = objective(items, x[rows], np.where(np.isfinite(theta), theta, 0.), method, 0)
    with np.errstate(invalid="ignore"):
        keep = shown & (status == FINITE) & (G[0] - F[0] <= MARGIN) & (abs(F[1]) <= AGREE) & (abs(sd / se - 1) <= SE_AGREE)
    new = (status == FINITE) & ~keep; drop = status != FINITE; col = ["Yetenek (θ)", "SH (θ)", "KKT artık"]
    if new.any():
        frame.loc[rows[new], col] = np.c_[theta, se, score][new]; frame.loc[rows[new], "Durum"] = DONE
    lose = drop & shown
    if lose.any():
        frame.loc[rows[lose], col] = np.nan; frame.loc[rows[lose], "Durum"] = [NOTES[s] for s in status[lose]]
    return frame


def posterior(items, x, step=1 / 64, limit=20.):
    """Posterior mean and SD under N(0, 1) by the trapezoidal rule, with a proved bound on the error of both.

    For |Im t| <= w = pi/(2 max|a|) every |P| <= c+d and |Q| <= 2-c-d, so the k-th moment integral of the rule is wrong by at most
    2 B m_k/(exp(2 pi w/h)-1), B = prod max(c+d, 2-c-d) exp(w^2/2), m = (1, sqrt(1+w^2), 1+w^2) (Trefethen and Weideman 2014,
    theorem 5.1). Dropping |t| > limit changes a moment by at most four normal tail integrals from limit - h."""
    a, _, c, d = items; x = np.asarray(x, float); seen = np.isfinite(x); t = np.arange(-limit, limit + step / 2, step)
    P, Q, _ = kernel(items, t, 0)[0]; f = (x == 1) @ P.T + (x == 0) @ Q.T - .5 * t * t - .5 * np.log(2 * np.pi) + np.log(step)
    top = f.max(1); w = np.exp(f - top[:, None]); m0 = w.sum(1); mean = w @ t / m0; var = (w * (t - mean[:, None]) ** 2).sum(1) / m0
    with np.errstate(divide="ignore", over="ignore"):
        width = np.minimum(np.pi / (2 * np.maximum((abs(a) * seen).max(1), 1e-300)), 5.)
        turn = 2 * np.pi * width / step
        strip = np.log(2) + (seen * np.log(np.maximum(c + d, 2 - c - d))).sum(1) + width ** 2 / 2 - turn - np.log(-np.expm1(-turn))
        tail = np.log(4 * (limit ** 2 + 2)) - .5 * (limit - step) ** 2
        size = np.log((1 + width ** 2) * (1 + abs(mean)) ** 2 + 1)
        e = np.exp(np.logaddexp(strip, tail) + size - top - np.log(m0))          # relative error of the centred moments
        sd = np.sqrt(var); bound = np.where(e < .5, np.maximum(4 * e, 4 * e * (1 + var) / sd), np.inf) + 64 * np.finfo(float).eps * (1 + abs(mean)) / np.minimum(sd, 1)
    weak = ~(bound <= 1e-9)                                 # very improbable patterns need a finer rule for the same proof
    if weak.any() and step > 1 / 1000:
        mean[weak], sd[weak], bound[weak] = posterior(items, x[weak], step / 4, limit)
    return mean, sd, bound


def posterior_scores(outcome, responses, identifiers=None, tolerance=1e-6):
    """EAP for a table that the registered GH241/GH481 check refuses. Same estimand and tolerance; the method column names the rule."""
    from core.irt_binary_methods import _inputs
    x, ids = _inputs(outcome, responses, identifiers)
    if np.isnan(x).any():
        raise ValueError("Eksiksiz yanıt gerekir.")
    parts = [posterior(chart(outcome), p) for p in np.array_split(x, len(x) // 1024 + 1)]
    mean, sd, bound = (np.concatenate(v) for v in zip(*parts))
    if not (np.isfinite(mean) & np.isfinite(sd) & (sd > 0) & (bound <= tolerance)).all():
        raise ValueError("Kişi quadrature denetimi geçmedi: kanıtlanmış hata sınırı 1e-6 altında değil; çıktı kapalı.")
    return pd.DataFrame({"Birey": ids, "Ham puan": x.sum(1).astype(int), "Yetenek (θ)": mean, "SH (θ)": sd, "Posterior SS (θ)": sd,
                         "Yöntem": "EAP (yamuk kuralı; GH241/GH481 uyuşmadı, kanıtlanmış hata sınırı)", "Model": outcome.model,
                         "Belirsizlik türü": "Madde kestirimlerine koşullu posterior SS; örnekleme SH/GA değil",
                         "Bilimsel durum": "NOT CERTIFIED — kişi geri kazanımı/kapsaması doğrulanmadı", "Quadrature max fark": bound})
