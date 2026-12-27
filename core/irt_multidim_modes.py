"""Accurate multidimensional EAP, posterior covariance, MAP and marginal likelihood at fixed items. No calibration.

The page integrates on a fixed Gauss-Hermite grid (15 nodes per axis by default). When the posterior is narrow compared with
the node spacing that grid gives a wrong mean and SD. Here every person has an own rule for the same posterior, under the
calibrated N(0, S) population and in the log domain without a probability floor.

1. log L is concave in theta for 2PL, GRM, PCM, GPCM, NRM and bifactor models, so with the normal prior the MAP is unique. Newton
   with exact score and curvature finds it.
2. The trapezoidal rule on a lattice t + G Z^q has the error sum of f^(k), k != 0, over the dual lattice. Each term is bounded before the
   integration from the analytic continuation of the response functions (_limits), so the spacing is chosen for a proved relative error.
   Comparing two lattices cannot replace this: lattices shifted by half a step on every axis share the error of k = (1, 1).
3. With t = MAP + A u, A A' the inverse curvature, only |u| <= R is summed. Tangent planes on the sphere bound log f in every direction,
   not only at sampled ones, and concavity bounds everything outside (_outside).
The reported check is the resulting bound on the error of the mean, SD, covariance and log marginal likelihood.
The SD is a posterior SD conditional on the items, not a sampling standard error."""
import functools
import itertools

import numpy as np
import pandas as pd
from scipy.special import expit, gamma, gammaincc, log_expit, logsumexp

VERSION, TOLERANCE, RIM, NODES, TARGETS = "multidim-lattice-2", 1e-4, 24., 60000, (1e-8, 1e-6, 1e-5)
FAMILIES = ("2PL", "Rasch", "1PL (a=1)", "Bifactor", "GRM", "PCM", "GPCM", "NRM")


def items(outcome):
    """Kind ('nominal' or 'graded'), slopes and intercepts in the calibrated parameterization."""
    model = outcome["fit"].model; p = {k: np.asarray(v, float) for k, v in model.parameters.items()}; name = outcome["model"]
    if name not in FAMILIES:
        raise ValueError("Bu model için kesin çok boyutlu puan yok.")
    if name == "NRM":
        return "nominal", p["slopes"], p["intercepts"]
    if name in ("2PL", "Rasch", "1PL (a=1)", "Bifactor"):
        a = np.asarray(model.get_loading_matrix(), float) if name == "Bifactor" else p["slopes"]; d = p["intercepts"]
        return "nominal", np.stack([0 * a, a], 1), np.stack([0 * d, d], 1)
    a = p["discrimination"]
    if name == "GRM":
        return "graded", a, -a.sum(1)[:, None] * p["thresholds"]
    k = np.arange(p["steps"].shape[1] + 1)
    return "nominal", a[:, None, :] * k[None, :, None], np.c_[np.zeros(len(a)), -a.sum(1)[:, None] * np.cumsum(p["steps"], 1)]


def log_likelihood(kind, A, B, y, t):
    """log L of one response row (missing: negative) at each row of t."""
    j = np.flatnonzero(y >= 0); k = y[j]; i = np.arange(len(j))
    if not len(j):
        return np.zeros(len(t))
    if kind == "nominal":
        z = (t @ A[j].reshape(-1, t.shape[1]).T).reshape(len(t), len(j), -1) + B[j]; own = z[:, i, k]
        z = [z[:, :, c] - own for c in range(z.shape[2])]; top = np.maximum.reduce(z)       # -log P = log sum exp of the differences
        return -(top + np.log(sum(np.exp(v - top) for v in z))).sum(1)
    top = B.shape[1]; b = np.c_[np.full(len(B), np.inf), B, np.full(len(B), -np.inf)][j]; z = t @ A[j].T
    lo, hi, inner = b[i, k], b[i, k + 1], (k > 0) & (k < top)
    gap = np.zeros(len(j)); gap[inner] = np.log(-np.expm1(hi[inner] - lo[inner]))
    return (log_expit(z + lo) + log_expit(-z - hi) + gap).sum(1)


def slopes(kind, A, B, y, t):
    """Score of log L at each row of t."""
    j = np.flatnonzero(y >= 0); k = y[j]; i = np.arange(len(j))
    if kind == "nominal":
        z = np.einsum("nq,jcq->njc", t, A[j]) + B[j]; p = np.exp(z - logsumexp(z, axis=2, keepdims=True))
        return A[j][i, k].sum(0) - np.einsum("njc,jcq->nq", p, A[j])
    b = np.c_[np.full(len(B), np.inf), B, np.full(len(B), -np.inf)][j]; z = t @ A[j].T
    return (expit(-z - b[i, k]) - expit(z + b[i, k + 1])) @ A[j]


def slope_curvature(kind, A, B, y, t):
    """Score of log L and its exact negative Hessian at one theta."""
    j = np.flatnonzero(y >= 0); k = y[j]; i = np.arange(len(j))
    if kind == "nominal":
        z = A[j] @ t + B[j]; p = np.exp(z - logsumexp(z, axis=1, keepdims=True)); own = A[j][i, k]; d = A[j] - own[:, None, :]
        shift = np.einsum("jc,jcq->jq", p, d); return -shift.sum(0), np.einsum("jc,jcq,jcr->qr", p, d, d) - shift.T @ shift
    b = np.c_[np.full(len(B), np.inf), B, np.full(len(B), -np.inf)][j]; z = A[j] @ t; lo, hi = z + b[i, k], z + b[i, k + 1]
    return A[j].T @ (expit(-lo) - expit(hi)), (A[j].T * (expit(lo) * expit(-lo) + expit(hi) * expit(-hi))) @ A[j]


def mode(kind, A, B, y, precision):
    """The unique MAP, the inverse observed curvature of the log posterior there, and the largest score component."""
    t = np.zeros(len(precision)); f = lambda v: log_likelihood(kind, A, B, y, v[None])[0] - .5 * v @ precision @ v; value = f(t)
    for _ in range(100):
        g, H = slope_curvature(kind, A, B, y, t); g = g - precision @ t; H = H + precision
        if abs(g).max() < 1e-10:
            break
        d = np.linalg.solve(H, g); s = 1.
        while not f(t + s * d) >= value + 1e-4 * s * (g @ d) - 1e-12 * (1 + abs(value)) and s > 1e-12:
            s /= 2
        t = t + s * d; value = f(t)
    return t, np.linalg.inv(H), float(abs(g).max())


def _limits(kind, A, B, y, axes, precision, need):
    """Largest spacing per axis for which every dual vector k has relative weight at most exp(-need |k|_inf), and the strip used.

    For real theta and a shift eta, |P_jk(theta + i eta)| <= P_jk(theta) sec(D_j/2)^m with D_j the range over categories of a_jc'eta
    (m = 1, or 2 for an inner GRM category), and the normal prior grows by exp(eta' S^-1 eta / 2). Shifting the contour along the axis
    with the largest |k_i| therefore bounds the Fourier coefficient at k by exp(phi_i(c) - 2 pi c |k_i|/h_i)."""
    j = np.flatnonzero(y >= 0); inner = (kind == "graded") * ((y[j] > 0) & (y[j] < B.shape[1])) + 1.
    D = abs(A[j] @ axes) if kind == "graded" else np.ptp(A[j] @ axes, axis=1)               # items x axes
    c = np.linspace(.02, .99, 98)[:, None] * np.minimum(np.pi / np.maximum(D.max(0, initial=0.), 1e-300), 12.)
    phi = .5 * c ** 2 * np.einsum("qi,qr,ri->i", axes, precision, axes) - np.einsum("j,cij->ci", inner, np.log(np.cos(c[:, :, None] * D.T / 2)))
    h = 2 * np.pi * c / (phi + need); best = h.argmax(0), np.arange(axes.shape[1])
    return h[best], c[best]


def _lattice(U, R):
    """Every integer n with |U n| <= R."""
    r = np.linalg.qr(U)[1]; n = np.zeros((1, 0)); left = np.array([R * R])
    for i in reversed(range(len(U))):
        c = -(n @ r[i, i + 1:]) / r[i, i]; w = np.sqrt(np.maximum(left, 0)) / abs(r[i, i]); lo = np.ceil(c - w)
        m = np.maximum(np.floor(c + w) - lo + 1, 0).astype(int); k = np.repeat(np.arange(len(n)), m)
        v = lo[k] + np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m); left = left[k] - (r[i, i] * (v - c[k])) ** 2; n = np.c_[v, n[k]]
    return n


@functools.lru_cache(maxsize=None)
def _net(q, n):
    """Directions through a grid on the surface of the cube, its cells by corner, and the largest chord from each corner of a cell."""
    g = np.tan(np.linspace(-np.pi / 4, np.pi / 4, n + 1)); face = np.stack(np.meshgrid(*[g] * (q - 1), indexing="ij"), -1)
    base = np.stack(np.meshgrid(*[np.arange(n)] * (q - 1), indexing="ij"), -1).reshape(-1, q - 1)
    e = np.concatenate([np.stack([np.insert(face[tuple((base + s).T)], a, sign, axis=1) for s in itertools.product((0, 1), repeat=q - 1)], 1)
                        for a in range(q) for sign in (-1., 1.)])
    e /= np.linalg.norm(e, axis=2, keepdims=True); chord = np.linalg.norm(e[:, :, None] - e[:, None], axis=3).max(2)
    flat, index = np.unique(e.reshape(-1, q).round(14), axis=0, return_inverse=True)
    return flat, index.reshape(chord.shape), chord


def _outside(kind, A, B, y, t, root, precision, top, R):
    """log f at the centre t and c with log f(u) <= log f(0) - c |u|/R for every |u| >= R. A concave function lies below each of its
    tangent planes; those at the corners of a cell bound log f on that part of the sphere, and concavity along rays does the rest."""
    q = len(t); best = -np.inf
    def value(s):
        return log_likelihood(kind, A, B, y, s) - .5 * np.einsum("nq,qr,nr->n", s, precision, s) - top
    centre = value(t[None])[0]
    if q == 1:
        return centre, centre - value(t + np.array([[-R], [R]]) @ root.T).max()
    for n in {2: (12, 24, 48), 3: (8, 16)}.get(q, (4,)):
        e, cell, chord = _net(q, n); s = t + R * e @ root.T; f = value(s)
        g = (slopes(kind, A, B, y, s) - s @ precision) @ root; radial = (g * e).sum(1); side = np.sqrt(np.maximum((g ** 2).sum(1) - radial ** 2, 0))
        best = max(best, centre - (f[cell] + R * (side[cell] * chord + np.maximum(-radial[cell], 0) * chord ** 2 / 2)).min(1).max())
        if best >= RIM:
            break
    return centre, best


def _sum(kind, A, B, y, t, precision, top, step, U, R):
    """Mass per lattice point, mean and covariance of theta - t on the lattice t + step Z^q in the ball."""
    v = _lattice(U, R) @ step.T; s = t + v; w = np.exp(log_likelihood(kind, A, B, y, s) - .5 * np.einsum("nq,qr,nr->n", s, precision, s) - top)
    total = w.sum(); mean = w @ v / total; return total, mean, (v.T * w) @ v / total - np.outer(mean, mean)


def moments(kind, A, B, y, precision, start):
    """Posterior mean, covariance, log marginal likelihood and a proved bound on the largest error of any of them (rounding apart)."""
    t, V, _ = start; q = len(t); sphere = 2 * np.pi ** (q / 2) / gamma(q / 2)
    top = log_likelihood(kind, A, B, y, t[None])[0] - .5 * t @ precision @ t
    scale = .5 * np.linalg.slogdet(precision)[1] - .5 * q * np.log(2 * np.pi)
    # Axes in which the largest possible information plus the prior precision is the identity.
    j = y >= 0; centred = A[j] if kind == "graded" else (A[j] - A[j].mean(1, keepdims=True)).reshape(-1, q)
    prior = np.linalg.cholesky(np.linalg.inv(precision)); size, turn = np.linalg.eigh(.5 * prior.T @ centred.T @ centred @ prior)
    axes = prior @ turn / np.sqrt(1 + np.maximum(size, 0)); n = np.arange(1, 40); count = (2. * n + 1) ** q - (2. * n - 1) ** q
    rules = [(target, *_limits(kind, A, B, y, axes, precision, np.log((3. ** q - 1) / target))) for target in TARGETS]

    def nodes(U, R):
        return sphere / q * R ** q / abs(np.linalg.det(U))
    for attempt in range(4):
        root = np.linalg.cholesky(V); chosen = None
        for R in 7.4 * 1.25 ** np.arange(8 if attempt == 3 else 1 + attempt):
            centre, c = _outside(kind, A, B, y, t, root, precision, top, R)
            if c >= RIM:
                chosen = next(((h, strip, target) for target, h, strip in rules if nodes(np.linalg.solve(root, axes * h), R) <= NODES), None); break
        if chosen or attempt == 3:
            break
        # A skewed posterior: move the centre and the ball to the moments of a rough sum, which carries no claim, and prove from there.
        step = axes * _limits(kind, A, B, y, axes, precision, np.log((3. ** q - 1) / 1e-2))[0]; U = np.linalg.solve(root, step)
        if nodes(U, 7.4) > NODES:
            return None
        _, shift, V = _sum(kind, A, B, y, t, precision, top, step, U, 7.4); t = t + shift
        if not np.linalg.eigvalsh(V)[0] > 0:
            return None
    if not chosen:
        return None
    h, strip, target = chosen; need = np.log((3. ** q - 1) / target); step = axes * h; U = np.linalg.solve(root, step)
    rho = (count * np.exp(-need * n)).sum(); delta = abs(axes * strip).max(1)
    total, mean, cov = _sum(kind, A, B, y, t, precision, top, step, U, R); cell = abs(np.linalg.det(step)); sd = np.sqrt(np.diag(cov))
    # At most volume(r + k)/cell lattice points lie within r, k the half diagonal of a cell. Summation by parts of |u|^p exp(-c |u|/R).
    k = .5 * np.linalg.norm(U, axis=0).sum(); lost = np.exp(centre) * sphere / q * (1 + k / R) ** q / (abs(np.linalg.det(U)) * total)
    tail = [lost * (R / c) ** (q + p) * gamma(q + p + 1) * gammaincc(q + p + 1, c) for p in range(3)]
    width = np.sqrt(np.diag(V)); t1 = abs(mean) * tail[0] + width * tail[1]; t2 = 2 * (mean ** 2 * tail[0] + width ** 2 * tail[2])
    high = (1 + rho) / (1 - rho) * (sd ** 2 + t2) + rho * delta ** 2 / (1 - rho); e = (1 + rho) * t1 + rho * (np.sqrt(high) + delta)
    low = (sd ** 2 * (1 - rho) / (1 + tail[0]) - rho * delta ** 2) / (1 + rho) - e ** 2
    bound = max(e.max(), (np.sqrt(high) - sd).max(), (sd - np.sqrt(np.maximum(low, 0))).max(), np.log1p(tail[0]) - np.log1p(-rho),
                (rho * (high + delta ** 2) + (1 + rho) * t2 + sd ** 2 * (rho + tail[0]) + e ** 2).max())
    return (t + mean, cov, top + scale + np.log(total * cell), bound) if bound <= TOLERANCE else None


def persons(outcome):
    """Unique response patterns once each: MAP, EAP, posterior covariance, log marginal likelihood and check per person."""
    kind, A, B = items(outcome); x = outcome["coded"].to_numpy(); x = np.where(np.isfinite(x.astype(float)), x, -1).astype(int)
    precision = np.linalg.inv(np.asarray(outcome["covariance"], float)); q = len(precision)
    patterns, where = np.unique(x, axis=0, return_inverse=True); rows = []
    for y in patterns:
        start = mode(kind, A, B, y, precision); m = moments(kind, A, B, y, precision, start) if start[2] < 1e-6 else None
        rows.append((start[0] if start[2] < 1e-6 else np.full(q, np.nan), start[1], *(m or (np.full(q, np.nan), np.full((q, q), np.nan), np.nan, np.nan))))
    return [np.array([r[i] for r in rows])[where.ravel()] for i in range(6)], (x >= 0).any(1)


LIMITS = {2: 5000, 3: 1000}                                # distinct response patterns computed on the page (about 3 and 25 ms each)
GRID = "EAP_fixed_grid"
TEXT = ("Kişi puanları kişiye uyarlanmış integralle hesaplandı. Sabit ızgaranın değerleri EAP_fixed_grid tablosundadır; "
        "arşivlenmiş R karşılaştırması o tablo içindir.")
REFUSED = "Kişiye uyarlanmış integral bu boyut veya veri büyüklüğünde uygulanmadı; EAP ve posterior SS sabit ızgaraya bağlıdır."


def refine(outcome, result):
    """The report with EAP, posterior SD and covariance and MAP of the same posterior, integrated accurately. The fixed-grid EAP
    table is kept under its own name. Item estimates, native log likelihood, AIC and BIC are unchanged."""
    out = {"metadata": dict(result["metadata"]), "tables": dict(result["tables"])}; meta, tables = out["metadata"], out["tables"]
    old = tables.get(GRID, tables.get("EAP"))
    if old is None:
        return result
    q = len(outcome["covariance"]); x = outcome["coded"].to_numpy()
    if outcome["model"] in ("GRM", "NRM") and {"IIF", "TIF", "SEM"} <= set(tables):
        from core.irt_exact_information import surfaces
        try:
            tables.update(surfaces(outcome, tables))        # the library drops categories with probability <= 1e-10
        except ValueError:
            pass                                            # thresholds not increasing along the loading: library tables stay
    if outcome["model"] not in FAMILIES or len(old) != len(x) or len(np.unique(x, axis=0)) > LIMITS.get(q, 0):
        meta["Person_integration"] = REFUSED
    else:
        (mode_, _, mean, cov, logm, gap), seen = persons(outcome); F = [f"F{j+1}" for j in range(q)]; D = [f"Posterior_SD_{f}" for f in F]
        cov[~seen] = np.nan; mean[~seen] = np.nan; mode_[~seen] = np.nan; sd = np.sqrt(np.einsum("nqq->nq", cov))
        eap = old.copy(); eap[F] = mean; eap[D] = sd
        difference = np.abs(np.c_[mean, sd] - old[F + D].to_numpy(float))
        tables["EAP"] = eap; tables[GRID] = old
        if "MAP" in tables:
            tables["MAP"] = tables["MAP"].copy(); tables["MAP"][F] = mode_
        if "PosteriorCovariance" in tables:
            c = tables["PosteriorCovariance"].copy(); order = pd.Series(np.arange(len(old)), index=old.ID)
            c["Covariance"] = cov[order.loc[c.ID].to_numpy(), c.Row.to_numpy(int) - 1, c.Column.to_numpy(int) - 1]; tables["PosteriorCovariance"] = c
        meta.update(Person_integration=TEXT, Person_integration_version=VERSION, Person_integration_check=float(np.nanmax(gap[seen])),
                    Persons_without_accurate_score=int(np.isnan(mean[seen]).any(1).sum()),
                    Fixed_grid_largest_error=float(np.nanmax(difference)), Persons_fixed_grid_error_above_0_01=int((np.nan_to_num(difference) > .01).any(1).sum()),
                    LogLik_accurate_at_estimates=float(logm[seen].sum()))
        if "Output_scope" in tables:
            scope = tables["Output_scope"].copy(); row = scope.Output.isin(["EAP/posterior SD", "Full posterior covariance", "MAP person mode"])
            scope.loc[row, "Qualification"] = TEXT; tables["Output_scope"] = scope
    if "Summary" in tables:
        tables["Summary"] = pd.DataFrame([dict(Setting=k, Value=str(v)) for k, v in meta.items()])
    return out
