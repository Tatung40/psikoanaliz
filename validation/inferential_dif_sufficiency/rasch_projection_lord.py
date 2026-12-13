"""Model-based DIF on the registered fixture: KL projection of the true 2PL law onto the 1PL free-sigma model per group.

Exact identity: the Rasch MML log-likelihood depends on data only through item totals and the raw-score distribution, so
the population projection (b_g, sigma_g) = argmax E_true[log L_Rasch] is computed from exact expected item totals and the
exact score law (Lord-Wingersky + Gauss-Hermite 201 = quadrature). For a correctly specified model (2PL Lord/Wald, GRM LR,
Raju on 2PL) the projection equals the truth, so a DIF-free item has zero population difference (theorem). For 1PL free
sigma under heterogeneous slopes the linked population differences d_j below are nonzero, so the Lord statistic's
noncentrality grows linearly in N (asymptotic Type I -> 1). Type I values use a diagonal-information SE (approximation).
"""
import json, sys
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.stats import ncx2, chi2
from weighted_score_mh import A, B, K
x, q = hermegauss(201); q = q / q.sum()

def true_stats(mu):
    th = x + mu; P = 1 / (1 + np.exp(-A[:, None] * (th[None] - B[:, None])))
    dist = np.zeros((K + 1, len(x))); dist[0] = 1
    for j in range(K):
        new = dist * (1 - P[j]); new[1:] += dist[:-1] * P[j]; dist = new
    return P @ q, dist @ q                                        # E[x_j], P(R = r)

def rasch_fit(Ex, pr):
    def nll(par):
        b, s = par[:K], np.exp(par[K]); th = s * x
        lg = -np.log1p(np.exp(th[None] - b[:, None])).sum(0)      # sum_j log(1 - P_j) = -sum log(1+e^{th-b})
        lp = np.log(np.exp(np.arange(K + 1)[:, None] * th[None] + lg[None]) @ q)
        return Ex @ b - pr @ lp
    r = minimize(nll, np.r_[np.zeros(K), 0.], method="BFGS", options=dict(gtol=1e-11, maxiter=5000))
    g = np.array([(nll(r.x + h) - nll(r.x - h)) / 2e-6 for h in 1e-6 * np.eye(K + 1)])
    return r.x[:K], float(np.exp(r.x[K])), float(abs(g).max())       # stationarity: max |gradient|

def main(out):
    res = {}
    bR, sR, okR = rasch_fit(*true_stats(0.0)); bF, sF, okF = rasch_fit(*true_stats(-0.5))
    diff = bF - bR; d = diff - diff.mean()                         # mean/mean link over all (DIF-free) items
    out_types = {}
    for nr, nf in ((500, 500), (1000, 200)):
        ExR, _ = true_stats(0.0); ExF, _ = true_stats(-0.5)
        var = 1 / (nr * ExR * (1 - ExR)) + 1 / (nf * ExF * (1 - ExF))   # diagonal-information approximation
        nc = d ** 2 / var; t1 = 1 - ncx2.cdf(chi2.ppf(.95, 1), 1, nc)
        out_types[f"{nr}/{nf}"] = dict(max_TypeI_approx=float(t1.max()), items_over_075=int((t1 > .075).sum()))
    res = dict(max_abs_gradient=[okR, okF], sigma=[sR, sF], linked_difference_d=d.tolist(), max_abs_d=float(abs(d).max()),
               slopes=A.tolist(), TypeI_approx=out_types)
    Path(out).write_text(json.dumps(res, indent=1) + "\n"); print({k: v for k, v in res.items() if k not in ("linked_difference_d", "slopes")})

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "RASCH_PROJECTION_LORD.json")
