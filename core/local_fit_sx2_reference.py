# SPDX-License-Identifier: GPL-3.0-or-later
"""Large-sample null distribution of S-X2 for the PCM and the RSM when all parameters are estimated together.

Written from the derivation in validation/polytomous_local_fit/SX2_NULL_DISTRIBUTION.md; sources: Chernoff and Lehmann (1954),
Moore (1978), Andersen (1973), Imhof (1961), Daniels (1954).

O - E of one item, given the numbers of persons N_s with each total score, has the large-sample covariance matrix
    C = V - L I^-1 L',
V: multinomial covariance within the scores, L: derivative of E in the model parameters, I: information of all responses. The
pooled S-X2 is a quadratic form in O - E, so its limit is a weighted sum of independent chi-square(1) variables. The weights are
the eigenvalues of D^-1/2 A C A' D^-1/2 (A: pooling, D: expected frequencies). A whole number of degrees of freedom would need
weights of 0 and 1 only; the weights that the estimation changes lie between these values.

In both models the total score is sufficient for the latent variable, so the distribution of the responses given the total score
does not depend on it. This gives L in closed form from one latent value; the latent variance has no part in L. It also splits
the information without enumeration of response patterns:
    I = sum_s N_s Cov(category indicators | s) + n sum_s P_s' (P_s')^T / P_s,   P_s: probability of the total score s.
The first part contains the information V holds about the parameters, so C has no negative eigenvalue.

The application shows only the mean of the limit. tail() gives p-values for the validation study; they did not meet every
registered criterion and are not shown to users.
"""
import numpy as np
from scipy.optimize import brentq

from core import local_fit_models as models
from core.local_fit_statistics import Unavailable, _add_item, score_distributions

MODELS = ("PCM", "RSM")
FAILED = "S-X² için referans dağılım hesaplanamadı."


def tail(x, weights):
    """P(sum of weights * chi-square(1) > x), relative error about 1e-11 also in the far tail.

    Inversion of the moment generating function by the trapezoidal rule along t = c + iu + b u^2. c is the saddle point, b the
    curvature of the path of steepest descent there. The path runs around the cut [1 / (2 max weight), inf).
    """
    a = np.asarray(weights, float)
    if not (len(a) and np.isfinite(a).all() and np.isfinite(x) and (a > 0).all()):
        raise Unavailable(FAILED)
    if x <= 0:
        return 1.
    x, a = x / a.max(), a / a.max()
    c = brentq(lambda t: np.sum(a / (1 - 2 * t * a)) - x - 1 / t, 1e-300, .5 * (1 - 1e-13), xtol=1e-16)
    k = a / (1 - 2 * c * a)
    second, third = 2 * np.sum(k ** 2) + 1 / c ** 2, 8 * np.sum(k ** 3) - 2 / c ** 3
    b = max(third / (6 * second), .02 / c)
    peak = -.5 * np.log(1 - 2 * c * a).sum() - c * x - np.log(c)
    old = None
    for h in (.2, .1, .05, .025, .0125):
        total, n, step = .5, 0, h / np.sqrt(second)
        while n < 400000:
            u = step * np.arange(n + 1, n + 401)
            t = c + 1j * u + b * u * u
            f = (np.exp(-.5 * np.log(1 - 2 * t[:, None] * a).sum(1) - t * x - np.log(t) - peak) * (1j + 2 * b * u)).imag
            total, n = total + f.sum(), n + 400
            if abs(f[-40:]).max() < 1e-17:
                break
        new = total * step / np.pi
        if old is not None and abs(new - old) <= 1e-11 * new:
            return float(min(np.exp(peak) * new, 1.))
        old = new
    raise Unavailable(FAILED)


class Reference:
    """Null distribution of the pooled S-X2 of every item at one calibration of the PCM or the RSM.

    persons: number of persons without missing responses for every total score; they form the S-X2 table.
    incomplete: responses of the other persons in the calibration. They only add information about the parameters.
    """

    def __init__(self, fit, persons, incomplete=None):
        self.curves, self.v = curves, v = fit["curves"], fit["v"]
        if curves.model not in MODELS:
            raise ValueError("Geçersiz model.")
        J, K = curves.J, curves.K
        self.p = [q[0] for q in curves.probabilities(v, np.zeros(1))]            # category probabilities at one latent value
        batch = [np.repeat(q[None], J, 0) for q in self.p]                       # column i: the test without item i
        for i, q in enumerate(batch):
            q[i] = np.eye(1, K[i])
        self.without, self.rest = score_distributions(batch)                     # rest[j][:, i]: without the items i and j
        self.persons = np.asarray(persons, float)
        inside = np.concatenate([np.tensordot(self.persons, self.conditional(i)[1], 1) for i in range(J)])
        score = self._score_information(*models.grid(fit["nodes"]))
        self.information = self.in_parameters(self.in_parameters(inside).T).T + self.persons.sum() * score
        if incomplete is not None and len(incomplete):
            self.information += self._incomplete(incomplete, fit["nodes"])
        self.covariance = np.linalg.inv(self.information)                        # of the parameter estimates

    def _score_information(self, z, w):
        """Information of the total score of one person."""
        curves = self.curves
        P = curves.probabilities(self.v, z)
        total, rest = score_distributions(P)
        S, change = len(total), []
        for j, q in enumerate(P):
            for m in range(q.shape[1]):
                joint = np.zeros_like(total)
                joint[m:m + len(rest[j])] = rest[j]
                change.append(((joint - total) * q[:, m]) @ w)
        mean = sum(q @ np.arange(q.shape[1]) for q in P)
        D = self.in_parameters(np.column_stack(change))
        D[:, 0] = ((np.arange(S)[:, None] - mean) * total) @ (w * z) * np.exp(self.v[0])
        marginal = total @ w
        if not (marginal > 1e-290).all():
            raise Unavailable(FAILED)
        D /= np.sqrt(marginal)[:, None]
        return D.T @ D

    def _incomplete(self, x, nodes):
        """Observed information of the persons with missing responses, without negative directions."""
        data, (z, w), v = models.Data(x, self.curves), models.grid(nodes), self.v
        slope = lambda t: models._objective(t, self.curves, data, z, w)[1] * data.n
        h = 1e-5 * np.maximum(1., abs(v))
        info = np.array([(slope(v + e) - slope(v - e)) / (2 * e.max()) for e in np.diag(h)])
        value, vector = np.linalg.eigh((info + info.T) / 2)
        return (vector * np.maximum(value, 0.)) @ vector.T

    def conditional(self, i):
        """P(X_i = k | s), scores x categories, and its derivative in log category weight (j, m), one column per row of Curves."""
        curves, S, K = self.curves, len(self.without), self.curves.K[i]
        marginal = _add_item(self.without[:, i:i + 1], self.p[i][None])[:S, 0]
        if not (marginal > 1e-290).all():
            raise Unavailable(FAILED)
        def shifted(values, by):
            out = np.zeros(S)
            out[by:by + len(values)] = values[:S - by]
            return out
        pi = np.column_stack([q * shifted(self.without[:, i], k) for k, q in enumerate(self.p[i])]) / marginal[:, None]
        joint = np.zeros((S, K, len(curves.item)))                               # P(X_i = k, X_j = m | s)
        for row, (j, m) in enumerate(zip(curves.item, curves.code)):
            for k in range(K):
                if j == i:
                    joint[:, k, row] = pi[:, k] * (k == m)
                else:
                    joint[:, k, row] = self.p[i][k] * self.p[j][m] * shifted(self.rest[j][:, i], k + m) / marginal
        return pi, joint - pi[:, :, None] * joint.sum(1, keepdims=True)

    def in_parameters(self, change):
        """Chain rule in the last axis: from the log category weights to the free parameters. The latent standard deviation, the
        first parameter, gets 0."""
        curves, none = self.curves, np.zeros(change.shape[:-1] + (1,))
        if curves.model == "PCM":
            return np.concatenate([none, change[..., curves.free]], -1)
        location = np.add.reduceat(change * curves.code, curves.first, axis=-1)
        steps = [change[..., curves.code == m].sum(-1)[..., None] for m in range(1, curves.K[0] - 1)]
        return np.concatenate([none, location] + steps, -1)

    def weights(self, i, groups):
        """Weights of the limit for the pooled cells of one item; groups: result of local_fit_statistics.pool."""
        pi, change = self.conditional(i)
        change = self.in_parameters(change)
        cells = [c for g in groups for c in g]
        share, L = np.zeros((len(cells), len(pi))), np.zeros((len(cells), change.shape[2]))
        for n, (_, _, members) in enumerate(cells):
            for s, k in members:
                share[n, s] += pi[s, k]                                          # part of a cell in the persons with score s
                L[n] += self.persons[s] * change[s, k]
        E = share @ self.persons
        C = (np.diag(E) - (share * self.persons) @ share.T - L @ self.covariance @ L.T) / np.sqrt(np.outer(E, E))
        values = np.linalg.eigvalsh((C + C.T) / 2)
        if not (values[0] > -1e-7 and values[-1] < 1 + 1e-7):
            raise Unavailable(FAILED)
        return values[values > 1e-9]
