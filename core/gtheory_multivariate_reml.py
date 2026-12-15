"""Multivariate G-theory: REML for the linked p(dot) x i(dot) design and subscore PRMSE/VAR.

Model (validation/gtheory_mvreml/PROTOCOL.json):
    y_pik = mu_k + p_pk + i_ik + e_pik,  p_p ~ N(0, S_p), i_i ~ N(0, S_i), e_pi ~ N(0, S_e).
Events (person, item) may lack some dimensions and need not be crossed completely (ignorable
missingness). REML is evaluated exactly through the mixed-model equations; every covariance matrix
is parameterised by its log-Cholesky factor, so only interior (positive definite) solutions exist.
"""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

SCOPE = ("Linked multivariate p x i: persons and items random, K=2..5, MAR-ignorable missing events or "
         "scores, Gaussian REML, interior solutions only. Plug-in PRMSE/VAR: no sampling uncertainty.")


def _chol(theta, k):
    L = np.zeros((k, k))
    L[np.tril_indices(k)] = theta
    L[np.diag_indices(k)] = np.exp(np.diag(L))
    return L


def _unchol(S):
    L = np.linalg.cholesky(S)
    L[np.diag_indices(len(S))] = np.log(np.diag(L))
    return L[np.tril_indices(len(S))]


class _Design:
    def __init__(self, data, person, item, dimension, score):
        df = data[[person, item, dimension, score]]
        if df.isna().any().any() or df.duplicated([person, item, dimension]).any():
            raise ValueError("Each (person, item, dimension) must be observed at most once without missing values.")
        self.dims = list(pd.unique(df[dimension]))
        self.people = list(pd.unique(df[person]))
        self.items = list(pd.unique(df[item]))
        k = self.K = len(self.dims)
        if not 2 <= k <= 5:
            raise ValueError("2-5 dimensions are required.")
        wide = df.pivot_table(index=[person, item], columns=dimension, values=score, aggfunc="first").reindex(columns=self.dims)
        p_ix = pd.Index(self.people).get_indexer(wide.index.get_level_values(0))
        i_ix = pd.Index(self.items).get_indexer(wide.index.get_level_values(1))
        Y = wide.to_numpy(float)
        obs = np.isfinite(Y)
        if not obs.any(axis=0).all():
            raise ValueError("Every dimension needs observations.")
        self.P, self.I, self.n = len(self.people), len(self.items), int(obs.sum())
        self.groups = []  # one entry per missingness pattern
        for pattern in np.unique(obs, axis=0):
            rows = (obs == pattern).all(axis=1)
            self.groups.append((pattern, p_ix[rows], i_ix[rows], np.where(obs[rows], Y[rows], 0.)))
        self.q = k * (1 + self.P + self.I)

    def neg2reml(self, Sp, Si, Se):
        k, P, I = self.K, self.P, self.I
        XX = np.zeros((k, k)); XZp = np.zeros((P, k, k)); XZi = np.zeros((I, k, k))
        ZpZp = np.zeros((P, k, k)); ZiZi = np.zeros((I, k, k)); ZpZi = np.zeros((P, I, k, k))
        bx = np.zeros(k); bp = np.zeros((P, k)); bi = np.zeros((I, k)); yRy = 0.; logR = 0.
        for pattern, pi, ii, Y in self.groups:
            S = np.ix_(pattern, pattern)
            Rinv = np.zeros((k, k)); sub = np.linalg.inv(Se[S]); Rinv[S] = sub
            logR += len(pi) * np.linalg.slogdet(Se[S])[1]
            m = len(pi); v = Y @ Rinv  # Rinv symmetric
            XX += m * Rinv; bx += v.sum(0); yRy += np.einsum("ij,ij->", v, Y)
            cp = np.bincount(pi, minlength=P); ci = np.bincount(ii, minlength=I)
            XZp += cp[:, None, None] * Rinv; ZpZp += cp[:, None, None] * Rinv
            XZi += ci[:, None, None] * Rinv; ZiZi += ci[:, None, None] * Rinv
            ZpZi[pi, ii] = Rinv
            np.add.at(bp, pi, v); np.add.at(bi, ii, v)
        Gp, Gi = np.linalg.inv(Sp), np.linalg.inv(Si)
        q = self.q; C = np.zeros((q, q)); o1, o2 = k, k + P * k
        C[:k, :k] = XX
        C[:k, o1:o2] = XZp.transpose(1, 0, 2).reshape(k, P * k)  # X'R^-1 Z_p (Rinv symmetric)
        C[:k, o2:] = XZi.transpose(1, 0, 2).reshape(k, I * k)
        C[o1:o2, o1:o2] = np.kron(np.eye(P), Gp)
        C[o2:, o2:] = np.kron(np.eye(I), Gi)
        for a in range(P):
            C[o1 + a * k:o1 + (a + 1) * k, o1 + a * k:o1 + (a + 1) * k] += ZpZp[a]
        for b in range(I):
            C[o2 + b * k:o2 + (b + 1) * k, o2 + b * k:o2 + (b + 1) * k] += ZiZi[b]
        C[o1:o2, o2:] = ZpZi.transpose(0, 2, 1, 3).reshape(P * k, I * k)
        C = np.triu(C) + np.triu(C, 1).T
        rhs = np.concatenate([bx, bp.ravel(), bi.ravel()])
        cf = cho_factor(C, lower=True)
        sol = cho_solve(cf, rhs)
        logC = 2 * np.log(np.diag(cf[0])).sum()
        logG = P * np.linalg.slogdet(Sp)[1] + I * np.linalg.slogdet(Si)[1]
        return logR + logG + logC + yRy - rhs @ sol + (self.n - k) * np.log(2 * np.pi), sol[:k]


def fit(data, person, item, dimension, score, start=None):
    d = _Design(data, person, item, dimension, score)
    k = d.K; t = k * (k + 1) // 2

    def unpack(x):
        return [(L := _chol(x[j * t:(j + 1) * t], k)) @ L.T for j in range(3)]

    def f(x):
        try:
            return d.neg2reml(*unpack(x))[0]
        except (np.linalg.LinAlgError, ValueError):
            return np.inf

    def grad(x, h=1e-6):
        g = np.empty_like(x)
        for j in range(len(x)):
            e = np.zeros_like(x); e[j] = h
            g[j] = (f(x + e) - f(x - e)) / (2 * h)
        return g

    if start is None:
        v = data.groupby(dimension)[score].var().reindex(d.dims).to_numpy()
        start = [np.diag(v / 3)] * 3
    x = np.concatenate([_unchol(np.asarray(S, float)) for S in start])
    res = minimize(f, x, jac=grad, method="BFGS", options={"gtol": 1e-7, "maxiter": 2000})
    x = res.x
    for _ in range(20):  # Newton polish on the exact objective (finite-difference Hessian of the gradient)
        g = grad(x)
        if np.abs(g).max() <= 1e-6:
            break
        H = np.array([(grad(x + e) - grad(x - e)) / 2e-5 for e in np.eye(len(x)) * 1e-5])
        step = np.linalg.solve((H + H.T) / 2, g)
        a = 1.
        while f(x - a * step) > f(x) and a > 1e-6:
            a /= 2
        x = x - a * step
    Sp, Si, Se = unpack(x)
    m2, mu = d.neg2reml(Sp, Si, Se)
    g = grad(x)
    mins = {n: float(np.linalg.eigvalsh(S)[0]) for n, S in zip(("person", "item", "residual"), (Sp, Si, Se))}
    ok = bool(np.abs(g).max() <= 1e-4 and min(mins.values()) > 1e-8)
    names = [str(v) for v in d.dims]
    return {"dimensions": names, "mean": mu, "universe": Sp, "item": Si, "residual": Se,
            "reml_loglik": -m2 / 2, "max_abs_gradient": float(np.abs(g).max()), "min_eigenvalues": mins,
            "counts": {"persons": d.P, "items": d.I, "scores": d.n}, "status": "INTERIOR REML" if ok else "NOT CERTIFIED",
            "scope": SCOPE}


def subscore_value(universe, residual, n_items, weights=None):
    """Haberman (2008) PRMSE and Feinberg-Wainer (2014) VAR for subscores averaged over the same
    n_items items of a linked design (relative error covariance residual / n_items)."""
    Sp = np.asarray(universe, float); Sd = np.asarray(residual, float) / n_items
    k = len(Sp); w = np.ones(k) if weights is None else np.asarray(weights, float)
    s = np.diag(Sp) / (np.diag(Sp) + np.diag(Sd))
    x = (Sp @ w) ** 2 / (np.diag(Sp) * (w @ (Sp + Sd) @ w))
    return pd.DataFrame({"PRMSE_s": s, "PRMSE_x": x, "VAR": s / x, "value_added": s > x})
