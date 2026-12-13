"""Sufficient weighted-score matching for observed-score DIF on the REGISTERED binary fixture
(validation/dif_validation_study.py: K=20, A_REF, B_REF, mu_F=-.5, groups 500/500 and 1000/200, dif=False null).

Proven (exact): under the 2PL with known slopes, P(x|theta) = h(x) exp(theta W(x)) / Z(theta), W = sum a_j x_j. Any
statistic that determines W (here (t, s) with t = #correct, s = sum k_j x_j, a_j = .7 + 1.1 k_j/19, encoded injectively as
integer weights 200 + k_j) is sufficient, so the law of x given the stratum is theta-free: a DIF-free studied item
(included in the matching score) is conditionally independent of group in every stratum, whatever the impact.
Therefore (i) the population MH noncentrality is exactly 0 and (ii) the exact conditional (stratified hypergeometric)
test has finite-sample Type I <= alpha; Holm over items gives exact FWER <= alpha (valid under any dependence).
Computed here: exact population noncentrality of the MH chi-square for total-score, exact-sufficient, lattice-rounded
and slope-error weights (Gauss-Hermite 201 in theta = quadrature; noncentral chi-square Type I = asymptotic).
"""
import json, sys
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import ncx2, chi2
K = 20; KJ = (7 * np.arange(K)) % 20; A = 0.7 + 1.1 * KJ / 19; B = np.linspace(-1.5, 1.5, K)

def stratum_law(w, mu, studied, a=A, b=B, n=201):
    x, q = hermegauss(n); q = q / q.sum(); th = x + mu
    P = 1 / (1 + np.exp(-a[:, None] * (th[None] - b[:, None]))); S = int(w.sum()) + 1
    dist = np.zeros((S, n)); dist[0] = 1
    for j in range(K):
        if j == studied: continue
        new = dist * (1 - P[j]); new[w[j]:] += dist[:S - w[j]] * P[j]; dist = new
    y0 = (dist * (1 - P[studied])) @ q                       # stratum = rest + w_studied * y (studied item included)
    y1 = np.zeros(S); y1[w[studied]:] = ((dist * P[studied]) @ q)[:S - w[studied]]
    return np.stack([y0, y1], 1)

def mh_noncentrality(w, studied, piF, mu=-0.5):
    R, F = (1 - piF) * stratum_law(w, 0.0, studied), piF * stratum_law(w, mu, studied)
    n = R.sum(1) + F.sum(1); m1 = R[:, 1] + F[:, 1]; nF = F.sum(1); ok = n > 1e-300
    dev = (F[ok, 1] - nF[ok] * m1[ok] / n[ok]).sum()
    var = (nF[ok] * (n[ok] - nF[ok]) * m1[ok] * (n[ok] - m1[ok]) / n[ok] ** 3).sum()
    return float(dev ** 2 / var)                              # per person (multiply by total N)

def main(out):
    rng_free = np.array([1, -1] * 10)                         # deterministic slope-error pattern (no randomness)
    schemes = {"total_score": np.ones(K, int), "exact_sufficient_(t,s)": 200 + KJ,
               "lattice_round_a*10": np.rint(A * 10).astype(int), "lattice_round_a*2": np.rint(A * 2).astype(int),
               "slope_error_+-0.10_round*100": np.rint((A + 0.10 * rng_free) * 100).astype(int),
               "slope_error_+-0.05_round*100": np.rint((A + 0.05 * rng_free) * 100).astype(int)}
    res = {}
    for name, w in schemes.items():
        res[name] = {}
        for (nr, nf) in ((500, 500), (1000, 200)):
            N = nr + nf; piF = nf / N; nc = [mh_noncentrality(w, j, piF) * N for j in range(K)]
            t1 = [float(1 - ncx2.cdf(chi2.ppf(.95, 1), 1, v)) if v > 1e-14 else 0.05 for v in nc]
            res[name][f"{nr}/{nf}"] = dict(max_noncentrality=float(max(nc)), max_TypeI=max(t1), mean_TypeI=float(np.mean(t1)),
                                           items_TypeI_over_075=int(sum(t > .075 for t in t1)))
        print(name, {k: (round(v["max_TypeI"], 4), v["items_TypeI_over_075"]) for k, v in res[name].items()})
    Path(out).write_text(json.dumps(dict(fixture="validation/dif_validation_study.py (K=20, A_REF, B_REF, mu=-.5, dif=False)",
        registered_type1_band=[.025, .075], quadrature="Gauss-Hermite 201", typeI="asymptotic noncentral chi2(1) at registered N",
        schemes={k: v.tolist() for k, v in schemes.items()}, results=res), indent=1) + "\n")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "WEIGHTED_SCORE_MH.json")
