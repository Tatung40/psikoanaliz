"""Accurate multidimensional EAP, posterior covariance, MAP and marginal likelihood at fixed items. No calibration.

The page integrates on a fixed Gauss-Hermite grid (15 nodes per axis by default). When the posterior is narrow compared with
the node spacing that grid gives a wrong mean and SD. Here every person has an own rule for the same posterior, under the
calibrated N(0, S) population and in the log domain without a probability floor.

1. log L is concave in theta for 2PL, GRM, PCM, GPCM, NRM and bifactor models, so with the normal prior the MAP is unique. Newton
   with exact score and curvature finds it.
2. With t = MAP + A u, A A' the inverse curvature, the trapezoidal rule is applied on the lattice h Z^q in the ball |u| <= R.
   For a smooth, nearly normal integrand its error falls like exp(-2 pi^2/h^2). A second lattice shifted by h/2 is an equally accurate
   independent rule. Their difference is the reported check; the reported value uses both.
3. By concavity the log density falls at least linearly beyond the ball, so R grows until the density on the rim is negligible.
The SD is a posterior SD conditional on the items, not a sampling standard error."""
import itertools

import numpy as np
import pandas as pd
from scipy.special import expit, log_expit, logsumexp

VERSION, TOLERANCE, RIM, NODES = "multidim-lattice-1", 1e-4, np.log(1e-10), 60000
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


def _ball(q, h, R, shift):
    axis = np.arange(-np.ceil(R / h) - 1, np.ceil(R / h) + 2) * h + shift * h / 2
    u = np.stack(np.meshgrid(*[axis] * q, indexing="ij"), -1).reshape(-1, q); r = (u ** 2).sum(1)
    return u[r <= R * R], r[r <= R * R] > (R - h) ** 2


def moments(kind, A, B, y, precision, start):
    """Posterior mean, covariance, log marginal likelihood and the difference between the two lattices."""
    t, V, _ = start; q = len(t); root = np.linalg.cholesky(V); h, R = .8, 6.8
    top = log_likelihood(kind, A, B, y, t[None])[0] - .5 * t @ precision @ t
    scale = .5 * np.linalg.slogdet(precision)[1] + np.log(np.diag(root)).sum() - .5 * q * np.log(2 * np.pi)
    for _ in range(12):
        if np.pi ** (q / 2) * (R / h) ** q / {1: .886, 2: 1., 3: 1.329, 4: 2., 5: 3.323, 6: 6.}[q] > NODES:
            return None
        parts = []; rim = -np.inf
        for shift in (0, 1):
            u, edge = _ball(q, h, R, shift); v = u @ root.T; s = t + v
            f = log_likelihood(kind, A, B, y, s) - .5 * np.einsum("nq,qr,nr->n", s, precision, s) - top; rim = max(rim, f[edge].max())
            w = np.exp(f); m0 = w.sum(); m = w @ v / m0; parts.append((m0 * h ** q, m, (v.T * w) @ v / m0 - np.outer(m, m)))
        if rim > RIM:
            R *= 1.3; continue
        (a0, a1, a2), (b0, b1, b2) = parts; sd = [np.sqrt(np.diag(c)) for c in (a2, b2)]
        gap = max(abs(a1 - b1).max(), abs(sd[0] - sd[1]).max(), abs(np.log(a0 / b0)))
        if gap <= TOLERANCE:
            w = a0 / (a0 + b0); mean = w * a1 + (1 - w) * b1; d = a1 - b1
            return t + mean, w * a2 + (1 - w) * b2 + w * (1 - w) * np.outer(d, d), top + scale + np.log((a0 + b0) / 2), gap
        h /= 1.5
    return None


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
