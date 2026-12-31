# SPDX-License-Identifier: GPL-3.0-or-later
"""Marginal ML calibration for the local dependence and item fit page: GRM, PCM, GPCM, RSM and NRM.

The estimators of the other pages need the same number of categories in every item. This one also accepts items with
different numbers of categories and missing responses, and it is used only by core.local_fit_polytomous.

Models, with z ~ N(0, 1) and category codes k = 0..K_i - 1
  GRM  (Samejima, 1969)   P(X_i >= k) = logistic(a_i z + d_ik), d_i1 > d_i2 > ...
  GPCM (Muraki, 1992)     P(X_i = k) proportional to exp(k a_i z + d_ik), d_i0 = 0
  PCM  (Masters, 1982)    P(X_i = k) proportional to exp(k theta + d_ik), theta = sigma z with free sigma
  RSM  (Andrich, 1978)    the PCM with d_ik = k c_i + T_k and T_0 = T_{K-1} = 0; all items share the steps
  NRM  (Bock, 1972)       P(X_i = k) proportional to exp(a_ik z + d_ik), a_i0 = d_i0 = 0
The PCM and the RSM keep the slope at 1 and estimate the latent variance. They are the usual Rasch family models, not the
version with unit variance on the page of the PCM.

Likelihood: equally spaced nodes on [-6, 6] with normalized N(0, 1) weights, 61 nodes to begin with (as in R mirt). The number
of nodes rises until the log-likelihood of no person changes by more than NODE_TOLERANCE when the grid is halved. Missing
responses are left out of the likelihood, which is valid when they are missing at random (Rubin, 1976).
Solution: L-BFGS, then Newton steps until the largest score per person is at most SCORE_TOLERANCE. The observed information
must be positive definite with a condition number up to CONDITION; otherwise no parameters are returned.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit

MODELS = ("GRM", "PCM", "GPCM", "RSM", "NRM")
ORDERED = ("GRM", "PCM", "GPCM", "RSM")
MAX_CATEGORIES = 20
NODES = (61, 121, 241, 481)
NODE_TOLERANCE = 1e-6
SCORE_TOLERANCE = 1e-8
CONDITION = 1e8                            # same limit as core.irt_observed_polytomous


def grid(nodes):
    z = np.linspace(-6., 6., nodes)
    w = np.exp(-z * z / 2)
    return z, w / w.sum()


class Curves:
    """Category probabilities and their derivatives for one model and one set of category counts."""

    def __init__(self, model, categories):
        self.model, self.K = model, np.asarray(categories, int)
        self.J = len(self.K)
        self.item = np.repeat(np.arange(self.J), self.K)                      # item and code of each (item, category) row
        self.first = np.r_[0, np.cumsum(self.K)[:-1]]
        self.code = np.arange(len(self.item)) - self.first[self.item]
        self.free = np.flatnonzero(self.code > 0)
        self.split = self.first[1:]
        J, F = self.J, len(self.free)
        self.size = {"GRM": J + F, "GPCM": J + F, "PCM": 1 + F, "RSM": 1 + J + self.K[0] - 2, "NRM": 2 * F}[model]

    def lines(self, v):
        """Slope and intercept of every row in the metric of z. GRM: the row k > 0 holds the curve P(X >= k)."""
        J, s, d = self.J, np.zeros(len(self.item)), np.zeros(len(self.item))
        item, code = self.item[self.free], self.code[self.free]
        if self.model == "GRM":
            s[self.free] = v[:J][item]
            step = np.where(code == 1, v[J:], -np.exp(np.where(code == 1, 0., v[J:])))
            total = np.cumsum(step)
            start = np.r_[0, np.cumsum(self.K - 1)[:-1]]
            d[self.free] = total - np.r_[0, total][start][item]
        elif self.model == "NRM":
            s[self.free], d[self.free] = np.split(v, 2)
        elif self.model == "GPCM":
            s[self.free], d[self.free] = code * v[:J][item], v[J:]
        else:
            s[self.free] = code * np.exp(v[0])
            d[self.free] = v[1:] if self.model == "PCM" else code * v[1:J + 1][item] + np.r_[0., v[J + 1:], 0.][code]
        return s, d

    def _edges(self, s, d, z):
        """GRM: linear predictors of the curves above and below each category."""
        u = np.outer(s, z) + d[:, None]
        top = np.where((self.code > 0)[:, None], u, np.inf)
        bottom = np.full_like(u, -np.inf)
        inner = np.flatnonzero(self.code < self.K[self.item] - 1)
        bottom[inner] = u[inner + 1]
        return top, bottom

    def log_probabilities(self, v, z):
        """Rows (item, category) x nodes. The GRM uses logistic(u) - logistic(t) = logistic(u) logistic(-t) (1 - exp(t - u))."""
        s, d = self.lines(v)
        if self.model == "GRM":
            top, bottom = self._edges(s, d, z)
            with np.errstate(divide="ignore"):
                return log_expit(top) + log_expit(-bottom) + np.log(-np.expm1(bottom - top))
        eta = np.outer(s, z) + d[:, None]
        peak = np.maximum.reduceat(eta, self.first)
        return eta - peak[self.item] - np.log(np.add.reduceat(np.exp(eta - peak[self.item]), self.first))[self.item]

    def score(self, v, z, r):
        """Derivative of sum(r * log P) with respect to v; r: expected counts, rows x nodes."""
        J, item, code = self.J, self.item[self.free], self.code[self.free]
        s, d = self.lines(v)
        by_item = lambda x: np.bincount(item, x, J)
        if self.model == "GRM":
            top, bottom = self._edges(s, d, z)
            gap = -np.expm1(bottom - top)
            up = r[self.free] * (expit(-top) / (expit(-bottom) * gap))[self.free]
            down = r[self.free - 1] * (expit(bottom) / (expit(top) * gap))[self.free - 1]
            g = up - down
            slope, line = g @ z, g.sum(1)
            tail = np.cumsum(line[::-1])[::-1]                                # d_k contains the steps 1..k
            start = np.r_[0, np.cumsum(self.K - 1)[:-1]]
            after = np.r_[tail, 0.][start + self.K - 1][item]
            step = np.where(code == 1, 1., -np.exp(np.where(code == 1, 0., v[J:])))
            return np.r_[by_item(slope), (tail - after) * step]
        P = np.exp(self.log_probabilities(v, z))
        g = r - np.add.reduceat(r, self.first)[self.item] * P
        slope, line = (g @ z)[self.free], g.sum(1)[self.free]
        if self.model == "NRM":
            return np.r_[slope, line]
        if self.model == "GPCM":
            return np.r_[by_item(code * slope), line]
        common = np.exp(v[0]) * (code @ slope)
        if self.model == "PCM":
            return np.r_[common, line]
        return np.r_[common, by_item(code * line), np.bincount(code, line, self.K[0])[1:-1]]

    def probabilities(self, v, z):
        """One array per item, nodes x categories."""
        return np.split(np.exp(self.log_probabilities(v, z)).T, self.split, axis=1)

    def derivatives(self, v, z):
        """P, P' / P and P'' / P for every item; free of cancellation for all models."""
        s, d = self.lines(v)
        P = np.exp(self.log_probabilities(v, z))
        if self.model == "GRM":
            top, bottom = self._edges(s, d, z)
            a = v[:self.J][self.item][:, None]
            r = a * (expit(-top) - expit(bottom))
            q = r * r - a * a * (expit(top) * expit(-top) + expit(bottom) * expit(-bottom))
        else:
            mean = np.add.reduceat(s[:, None] * P, self.first)[self.item]
            r = s[:, None] - mean
            q = r * r - np.add.reduceat(r * r * P, self.first)[self.item]
        parts = [np.split(m.T, self.split, axis=1) for m in (P, r, q)]
        return list(zip(*parts))


def score_rows(x, curves):
    """PCM and RSM: rows over (item, category) and their frequencies that give the likelihood of the complete responses x and are
    a function of its sufficient statistics alone: the total scores and, for the PCM, the category frequencies of every item, for
    the RSM the item totals and the category frequencies of the table.

    log P(x) = sum of d over the responses + a function of the total score. Every matrix H with sum_k H = 1 per item,
    sum_jk k H = score and the observed sum of d on average therefore gives the same likelihood, up to a constant per row, and the
    same posterior distributions as the response patterns. Two tables with the same statistics give bit-identical results."""
    scores, count = np.unique(x.sum(1).astype(int), return_counts=True)
    number = np.array([np.bincount(c.astype(int), minlength=n)[:n] for c, n in zip(x.T, curves.K)], dtype=object)
    if curves.model == "PCM":
        mean = np.concatenate(list(number)).astype(float) / len(x)
    else:
        number = np.array([list(c) for c in number], int)
        pooled, code = number.sum(0) / number.sum(), np.arange(curves.K[0])
        mean = np.tile(pooled, curves.J)
        shift = (number @ code) / len(x) - pooled @ code
        mean[curves.first + 1] += shift
        mean[curves.first] -= shift
    H = np.tile(mean, (len(scores), 1))
    away = scores - (scores @ count) / len(x)
    H[:, 1] += away
    H[:, 0] -= away
    return H, count


class Data:
    """Distinct response patterns with their frequencies, as an indicator matrix over (item, category). PCM and RSM: the complete
    responses enter through score_rows."""

    def __init__(self, x, curves):
        x = x[np.isfinite(x).any(1)]
        whole = np.isfinite(x).all(1)
        if curves.model in ("PCM", "RSM") and whole.any():
            H, count = score_rows(x[whole], curves)
            rest = Data(x[~whole], curves) if not whole.all() else None
            self.n = len(x)
            self.H, self.count = (H, count) if rest is None else (np.vstack([H, rest.H]), np.r_[count, rest.count])
            return
        patterns, self.count = np.unique(np.where(np.isfinite(x), x, -1).astype(int), axis=0, return_counts=True)
        self.n = len(x)
        self.H = np.zeros((len(patterns), len(curves.item)))
        rows, items = np.nonzero(patterns >= 0)
        self.H[rows, curves.first[items] + patterns[rows, items]] = 1.

    def persons(self, curves, v, z, w):
        joint = self.H @ curves.log_probabilities(v, z) + np.log(w)
        peak = joint.max(1, keepdims=True)
        scaled = np.exp(joint - peak)
        total = scaled.sum(1, keepdims=True)
        return (peak + np.log(total))[:, 0], scaled / total


def _objective(v, curves, data, z, w):
    """Negative log-likelihood per person and its gradient."""
    with np.errstate(over="ignore", invalid="ignore"):
        value, post = data.persons(curves, v, z, w)
        gradient = curves.score(v, z, data.H.T @ (post * data.count[:, None]))
    if not (np.isfinite(value).all() and np.isfinite(gradient).all()):
        return 1e10, np.zeros_like(v)
    return -(data.count @ value) / data.n, -gradient / data.n


def _start(x, curves):
    """Moderate slopes in the direction of the first dimension of the response categories, and marginal intercepts. PCM and RSM:
    a function of the sufficient statistics (score_rows)."""
    K = curves.K
    data = Data(x, curves)
    share = (data.count @ data.H) / np.maximum(np.add.reduceat(data.count @ data.H, curves.first)[curves.item], 1)
    seen = np.add.reduceat(data.H, curves.first, axis=1)[:, curves.item]
    centred = (data.H - seen * share) / np.sqrt(np.maximum(share, 1e-6))
    weighted = centred * np.sqrt(data.count)[:, None]
    proxy = centred @ np.linalg.eigh(weighted.T @ weighted)[1][:, -1]                # first multiple correspondence dimension
    proxy -= np.average(proxy, weights=data.count)
    proxy /= np.sqrt(np.average(proxy ** 2, weights=data.count))
    mean = (data.count * proxy @ data.H) / np.maximum(data.count @ data.H, 1)       # mean proxy of each category
    if np.bincount(curves.item, curves.code * mean * share).sum() < 0:
        mean, proxy = -mean, -proxy
    centre = np.add.reduceat(share * curves.code, curves.first)
    if curves.model == "RSM":                                                       # steps of the whole table, locations from the item means
        pooled, top = np.log(np.maximum(share.reshape(-1, K[0]).mean(0), 1e-4)), K[0] - 1
        line, part = pooled - pooled[0], np.clip(centre / top, .01, .99)
        return np.r_[0., line[-1] / top + np.log(part / (1 - part)) - np.log(part.mean() / (1 - part.mean())), line[1:-1] - np.arange(1, top) * line[-1] / top]
    trend = np.sign(np.add.reduceat(share * (curves.code - centre[curves.item]) * mean, curves.first))
    trend[trend == 0] = 1.
    item, code = curves.item[curves.free], curves.code[curves.free]
    safe = np.log(np.maximum(share, 1e-4))
    if curves.model == "GRM":
        tail = np.array([share[curves.first[i] + k:curves.first[i] + K[i]].sum() for i, k in zip(item, code)])
        line = np.log(np.maximum(tail, 1e-4) / np.maximum(1 - tail, 1e-4)) * 1.2
        step = line.copy()
        inner = np.flatnonzero(code > 1)
        step[inner] = np.log(np.maximum(line[inner - 1] - line[inner], .05))
        return np.r_[trend, step]
    line = safe[curves.free] - safe[curves.first][item]
    if curves.model == "GPCM":
        return np.r_[.7 * trend, line]
    if curves.model == "PCM":
        return np.r_[0., line]
    slope = mean[curves.free] - mean[curves.first][item]
    return np.r_[np.clip(slope, -2., 2.), line]


def _solve(v, curves, data, nodes, full=True):
    """Maximum of the marginal likelihood on one grid: the point, the largest score per person and the information matrix."""
    z, w = grid(nodes)
    goal = lambda t: _objective(t, curves, data, z, w)
    for _ in range(3):
        v = minimize(goal, v, jac=True, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=6000, ftol=1e-15, gtol=1e-9, maxcor=30)).x
        if np.max(abs(goal(v)[1])) <= 1e-6:
            break
    if not full:
        return v, np.max(abs(goal(v)[1])), None
    for _ in range(4):
        h = 1e-5 * np.maximum(1., abs(v))
        info = np.array([(goal(v + e)[1] - goal(v - e)[1]) / (2 * e.max()) for e in np.diag(h)])
        info = (info + info.T) / 2
        size = np.max(abs(goal(v)[1]))
        eig = np.linalg.eigvalsh(info)
        if eig[0] <= eig[-1] / CONDITION:
            break
        for _ in range(8):
            if size <= SCORE_TOLERANCE / 100:
                break
            trial = v - np.linalg.solve(info, goal(v)[1])
            new = np.max(abs(goal(trial)[1]))
            if not new < size:
                break
            v, size = trial, new
        if size <= SCORE_TOLERANCE:
            break
    return v, size, info


def fit(x, model, categories, start=None, full=True):
    """x: persons x items with codes 0..K_i - 1 and NaN. Raises ValueError when no regular solution exists.

    full=False (replicates of the bootstrap) keeps the given start, uses 61 nodes and leaves out the information matrix.
    """
    curves = Curves(model, categories)
    data = Data(x, curves)
    v = _start(x, curves) if start is None else np.asarray(start, float)
    if not full:
        v, size, _ = _solve(v, curves, data, NODES[0], False)
        if size > 1e-6:
            raise ValueError("Kestirim yakınsamadı.")
        return dict(model=model, curves=curves, v=v, nodes=NODES[0])
    for nodes in NODES:
        v, size, info = _solve(v, curves, data, nodes)
        eig = np.linalg.eigvalsh(info)
        if size > SCORE_TOLERANCE or eig[0] <= eig[-1] / CONDITION:
            raise ValueError("Madde parametreleri bu veriyle belirlenemiyor: en çok olabilirlik çözümü yok ya da tek değil. "
                             "Çok az seçilen kategorileri birleştirin veya sorunlu maddeyi çıkarın.")
        value = data.persons(curves, v, *grid(nodes))[0]
        if np.max(abs(value - data.persons(curves, v, *grid(2 * nodes - 1))[0])) <= NODE_TOLERANCE:
            break
    else:
        raise ValueError("Olabilirlik integrali yeterli doğrulukla hesaplanamadı.")
    return dict(model=model, curves=curves, v=v, nodes=nodes, loglik=float(data.count @ value), n=data.n,
                parameters=curves.size, score=float(size), condition=float(eig[-1] / eig[0]))
