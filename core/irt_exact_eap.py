"""Response-pattern EAP and posterior SD in the log domain, without a probability floor, with a proved error bound. Items known.

Python mirt 1.2.0 clips category probabilities at 1e-10. On a pattern whose likelihood is that small where the posterior lies, the
library integrates a different likelihood, and every Gauss-Hermite grid agrees on the same wrong answer. Two library grids therefore
cannot detect it. Here the posterior is integrated from exact category log-probabilities on N(0, 1).

Error bound. For real t, |c| <= delta and D_j the range of the category slopes of item j,
  |p_jk(t + ic)| <= p_jk(t) sec(D_j c / 2)^q,   q = 2 for GRM and 1 otherwise,
because |1 + r exp(iv)| >= (1 + r) cos(v / 2). For 3PL and 4PL, P = c_j + (d_j - c_j) s with c_j, 1 - d_j >= 0 keeps the inequality for P
and 1 - P. So the trapezoidal rule has a relative error of at most rho, whatever the size of the pattern probability. This is the bound of
core.irt_masked_total; truncation is bounded there by normal tails because a likelihood is at most 1. Rounding is not
part of the proof; an allowance proportional to the size of the log-likelihood is added to the reported bound."""
import numpy as np
import pandas as pd
from scipy.special import log_expit, logsumexp

from core.irt_masked_total import BOUND, category_log_probabilities, error_bounds, quadrature_ratio

VERSION, TOLERANCE = "exact-eap-1", 1e-6                   # TOLERANCE is the registered limit of the person quadrature check
STEPS, LIMITS, RATIO = tuple(.04 / 2 ** i for i in range(7)), (20., 40., 80., 160.), 1e-11
METHOD = "EAP (tabansız yamuk kuralı; kanıtlanmış hata sınırı)"
REFUSAL = "Kişi quadrature denetimi geçmedi: kanıtlanmış hata sınırı 1e-6 altında değil; çıktı kapalı."


def items(model, name):
    """Family of the bound, D_j, category counts and the map theta -> log-probabilities (nodes, items, categories)."""
    p = {k: np.asarray(v, float) for k, v in model.parameters.items()}
    if name in ("Rasch", "1PL", "2PL", "3PL", "4PL"):
        b = p["difficulty"].ravel(); one = np.ones(len(b))
        a, c, d = (np.broadcast_to(p.get(k, v).ravel(), b.shape) for k, v in (("discrimination", one), ("guessing", 0 * one), ("upper", one)))
        if not ((c >= 0) & (c < d) & (d <= 1)).all():
            raise ValueError("Geçersiz ikili madde parametreleri.")
        with np.errstate(divide="ignore"):
            lc, ld, lq, lu = np.log(c), np.log(d), np.log1p(-c), np.log1p(-d)

        def logs(t):
            z = a * (np.asarray(t, float)[:, None] - b); lo, hi = log_expit(-z), log_expit(z)
            return np.stack([np.logaddexp(lq + lo, lu + hi), np.logaddexp(lc + lo, ld + hi)], 2)
        return "GPCM", abs(a), np.full(len(b), 2), logs
    C = np.asarray(model._n_categories, int)
    if name == "NRM":
        A, B = p["slopes"], p["intercepts"]
        if (C != A.shape[1]).any():
            raise ValueError("Eşit kategori sayısı gerekli.")

        def logs(t):
            z = np.asarray(t, float)[:, None, None] * A + B
            return z - logsumexp(z, axis=2, keepdims=True)
        return "GPCM", np.ptp(A, axis=1), C, logs
    if name == "RSM":                                       # common steps: PCM with steps b_j + tau_k
        name, p = "PCM", {"steps": p["difficulty"].reshape(-1, 1) + p["thresholds"].reshape(1, -1)}
    if name not in ("GRM", "PCM", "GPCM"):
        raise ValueError("Bu model için kesin EAP yok.")
    a = np.ones(len(C)) if name == "PCM" else p["discrimination"].ravel(); b = p["thresholds" if name == "GRM" else "steps"]

    def logs(t):
        out = np.full((len(t), len(C), C.max()), -np.inf)
        for j, lp in enumerate(category_log_probabilities(name, a, b, C, t)):
            out[:, j, :lp.shape[1]] = lp
        return out
    return name, abs(a) if name == "GRM" else abs(a) * (C - 1), C, logs


def posterior(spec, x):
    """Mean, SD, log pattern probability and the bound on the errors of mean and SD for each row; missing responses are skipped."""
    family, width, C, logs = spec; x = np.asarray(x, float); n = len(x); seen = np.isfinite(x)
    code = np.where(seen, x, 0).astype(int)
    if ((code < 0) | (code >= C) | (code != np.where(seen, x, 0))).any():
        raise ValueError("Yanıtlar geçerli kategori kodları veya NaN olmalıdır.")
    for step in STEPS:
        rho, delta = quadrature_ratio("GRM" if family == "GRM" else "GPCM", width, np.full(len(C), 2), step)   # D_j passed as it is
        if rho <= RATIO:
            break
    mean, sd, mass, bound = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.inf); left = np.arange(n)
    if rho > RATIO:
        return mean, sd, mass, bound
    for limit in LIMITS:
        half = round(limit / step); t = np.arange(-half, half + 1) * step
        base = np.log(step) - .5 * np.log(2 * np.pi) - .5 * t * t; table = logs(t)
        for part in np.array_split(left, max(1, len(left) * len(t) // 4_000_000)):
            f = np.repeat(base[None], len(part), 0)
            for k in range(C.max()):
                f += (seen[part] & (code[part] == k)) @ np.where(k < C, table[:, :, k], 0.).T
            m = logsumexp(f, axis=1); w = np.exp(f - m[:, None]); u = w @ t; s = np.sqrt((w * (t - u[:, None]) ** 2).sum(1))
            mean[part], sd[part], mass[part] = u, s, m
            rounding = 4 * np.finfo(float).eps * (len(C) + 10) * (1 + abs(m)) * (1 + abs(u))       # an allowance, not part of the proof
            bound[part] = error_bounds(u, s, m, limit, rho, delta).max(0) + rounding
        left = left[~(bound[left] <= BOUND)]
        if not len(left):
            break
    return mean, sd, mass, bound


def scores(model, name, x):
    """posterior() once per distinct response pattern."""
    x = np.asarray(x, float)
    if np.isinf(x).any() or (x < 0).any():
        raise ValueError("Yanıtlar geçerli kategori kodları veya NaN olmalıdır.")
    patterns, where = np.unique(np.where(np.isnan(x), -1., x), axis=0, return_inverse=True)
    parts = posterior(items(model, name), np.where(patterns < 0, np.nan, patterns))
    return tuple(v[np.ravel(where)] for v in parts)


def corrected(model, name, x, theta, sd):
    """Library EAP and SD kept bit for bit where both are within TOLERANCE of the proved values, else the proved values.

    Returns theta, SD, a mask of replaced rows and, per row, a bound on the error of what is reported."""
    mean, exact, _, bound = scores(model, name, x)
    if not (np.isfinite(mean) & (exact > 0) & (bound <= BOUND)).all():
        raise ValueError(REFUSAL)
    theta, sd = np.array(theta, float), np.array(sd, float)
    gap = np.fmax(np.where(np.isfinite(theta), abs(theta - mean), np.inf), np.where(np.isfinite(sd), abs(sd - exact), np.inf)) + bound
    new = ~(gap <= TOLERANCE); theta[new], sd[new], gap[new] = mean[new], exact[new], bound[new]
    return theta, sd, new, gap


def posterior_scores(outcome, responses, identifiers=None):
    """Complete-data EAP table when the registered GH241/GH481 check refuses the library grid. Same estimand, scale and tolerance."""
    x = np.asarray(responses, float); ids = pd.Series(list(identifiers) if identifiers is not None else np.arange(1, len(x) + 1))
    if not bool(getattr(outcome.fit, "converged", False)) or getattr(outcome.fit.model, "n_factors", 1) != 1:
        raise ValueError("Yakınsamış, tek boyutlu ve eşleşen model gerekli.")
    for name, expected in (("latent_mean", [0.]), ("latent_covariance", [[1.]])):
        value = getattr(outcome.fit, name, None)
        if value is not None and not np.array_equal(np.asarray(value, float), expected):
            raise ValueError("Yalnız tek boyutlu N(0,1) latent ölçek doğrulandı.")
    if x.ndim != 2 or not len(x) or x.shape[1] != outcome.n_items or not np.isfinite(x).all():
        raise ValueError("Eksiksiz yanıt gerekir.")
    if len(ids) != len(x) or ids.isna().any() or ids.duplicated().any():
        raise ValueError("Kişi kimlikleri aynı satır sırasıyla eksiksiz ve benzersiz olmalıdır.")
    theta, sd, _, bound = corrected(outcome.fit.model, outcome.model, x, np.full(len(x), np.nan), np.full(len(x), np.nan))
    return pd.DataFrame({"Birey": ids, "Ham puan": x.sum(1).astype(int), "Yetenek (θ)": theta, "SH (θ)": sd, "Posterior SS (θ)": sd,
                         "Yöntem": METHOD, "Model": outcome.model,
                         "Belirsizlik türü": "Madde kestirimlerine koşullu posterior SS; örnekleme SH/GA değil",
                         "Bilimsel durum": "NOT CERTIFIED — kişi geri kazanımı/kapsaması doğrulanmadı", "Quadrature max fark": bound})
