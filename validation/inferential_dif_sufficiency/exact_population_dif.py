"""Exact population law of observed-score DIF tests under impact and heterogeneous 2PL discrimination.

Deterministic (no simulation): the joint law of (group, rest score S, studied item Y) is computed exactly by a
Lord-Wingersky recursion over the other items and Gauss-Hermite integration over theta (201 nodes). The studied
item is DIF-free (identical item response function in both groups). If the population MH log-odds or the
population logistic-regression group effect is nonzero, the test's noncentrality grows linearly in N and its
Type I error tends to 1: no confirmatory FWER control is attainable as N grows.
"""
import json, sys
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import ncx2, chi2
from scipy.optimize import minimize

def joint(a, b, mu, studied, n=201):
    x, w = hermegauss(n); w = w / w.sum(); th = x + mu; J = len(a); others = [j for j in range(J) if j != studied]
    P = 1 / (1 + np.exp(-a[:, None] * (th[None, :] - b[:, None])))          # J x n
    dist = np.zeros((J, n)); dist[0] = 1.0                                     # rest-score law per node
    for j in others:
        new = np.zeros_like(dist); new[0] = dist[0] * (1 - P[j]); new[1:] = dist[1:] * (1 - P[j]) + dist[:-1] * P[j]; dist = new
    py = P[studied]
    return np.stack([(dist * (1 - py)) @ w, (dist * py) @ w], 1)                # (rest score, y) population law

def mh_population(a, b, muF, studied, matching="total"):
    R, F = joint(a, b, 0.0, studied), joint(a, b, muF, studied)
    if matching == "total":                       # total score = rest + y; MH strata on total
        def tot(T):
            K = T.shape[0]; out = np.zeros((K + 1, 2)); out[:K, 0] += T[:, 0]; out[1:, 1] += T[:, 1]; return out
        R, F = tot(R), tot(F)
    # population MH with equal group sampling fractions (pi = 1/2): alpha = sum R1 F0 / T  /  sum R0 F1 / T
    T = R.sum(1) + F.sum(1); m = T > 0
    num = (R[m, 1] * F[m, 0] / T[m]).sum(); den = (R[m, 0] * F[m, 1] / T[m]).sum()
    return float(np.log(num / den)), R, F

def lr_population(R, F):
    """KL projection of the exact law onto logit P(y)=b0+b1*s (H0) and +b2*g (H1); 2*N*(KL0-KL1) is the noncentrality."""
    rows = []
    for g, T in ((0, R), (1, F)):
        for s in range(T.shape[0]):
            for y in (0, 1): rows.append((g, s, y, 0.5 * T[s, y]))
    g, s, y, w = map(np.array, zip(*rows)); s = (s - s.mean()) / s.std()
    def nll(beta, X):
        eta = X @ beta; return -(w * (y * eta - np.logaddexp(0, eta))).sum()
    X0 = np.column_stack([np.ones_like(s), s]); X1 = np.column_stack([X0, g])
    f0 = minimize(nll, np.zeros(2), args=(X0,), method="BFGS", options=dict(gtol=1e-12)).fun
    f1 = minimize(nll, np.zeros(3), args=(X1,), method="BFGS", options=dict(gtol=1e-12)).fun
    return float(2 * (f0 - f1))                     # per-person noncentrality (multiply by N)

def main(out):
    J = 20; b = np.linspace(-2, 2, J); designs = {}
    for label, a in {"rasch": np.ones(J), "2PL_heterogeneous": np.tile([0.5, 1.0, 1.5, 2.0], J // 4)}.items():
        for muF in (0.0, -0.5, -1.0):
            res = {}
            for studied in (3, 4, 15):                                   # a = 2.0, 0.5, 2.0 in the 2PL design
                lor, R, F = mh_population(a, b, muF, studied)
                # MH chi-square noncentrality per person: lor^2 / (asymptotic variance per person) ~ lor^2 * Fisher info of the
                # pooled 2x2 strata; use the exact per-person LR projection as a conservative common yardstick.
                lam = lr_population(R, F)
                res[f"item{studied}_a{a[studied]}"] = dict(MH_population_log_odds=lor, LR_noncentrality_per_person=lam,
                    LR_TypeI={str(N): float(1 - ncx2.cdf(chi2.ppf(.95, 1), 1, N * lam)) if lam > 0 else 0.05 for N in (500, 1000, 2000, 5000, 20000)})
            designs[f"{label}_muF{muF}"] = res
    json.dump(dict(J=J, b=b.tolist(), quadrature=201, studied_item_DIF_free=True, designs=designs), open(out, "w"), indent=1)
    for k, v in designs.items():
        print(k, {i: (round(r["MH_population_log_odds"], 4), r["LR_TypeI"]["2000"]) for i, r in v.items()})

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "EXACT_POPULATION_DIF.json")
