"""RSM person interval with item-calibration uncertainty: monotone corner union (Berger-Boos type), NEW interval method.

Proven (exact): for fixed theta, R is stochastically decreasing in every delta_j and every tau_s (MLR in x of
exp(-delta*x - sum_{s<=x} tau_s)), so the exact inversion endpoints L(r; beta), U(r; beta) are nondecreasing in
every item parameter. Hence for any box B = [beta-, beta+]:  beta_true in B  =>  I(r; beta_true) within
[L(r; beta-), U(r; beta+)].  Calibration and person data are independent, so repeated-calibration coverage is at least
P(B covers beta_true) * (1 - alpha2).  Only the box coverage is asymptotic (Bonferroni Wald box from the exact
expected MML information at N = 300); everything else is exact.
"""
import json, sys, itertools
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import brentq
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).parent))
import exact_rsm_person as E
delta, tau, sigma, C, J = E.delta, E.tau, E.sigma, E.C, len(E.delta)
M = (C - 1) * J; N_CAL = 300; A1 = A2 = 1 - np.sqrt(0.95)

def law(theta, d, t):
    k = np.arange(C); ct = np.concatenate(([0.], np.cumsum(t))); dist = np.array([1.0])
    for dj in d:
        e = k * (theta - dj) - ct; p = np.exp(e - e.max()); p /= p.sum(); dist = np.convolve(dist, p)
    return dist

def ends(r, d, t, a=A2):
    L = -np.inf if r == 0 else brentq(lambda th: law(th, d, t)[r:].sum() - a / 2, -40, 40, xtol=1e-12)
    U = np.inf if r == M else brentq(lambda th: law(th, d, t)[:r + 1].sum() - a / 2, -40, 40, xtol=1e-12)
    return L, U

def expected_information():
    """Exact expected MML Fisher information per person over all C^J patterns (GH 61 quadrature in theta)."""
    pats = np.array(list(itertools.product(range(C), repeat=J)))            # 65536 x 8
    x, w = hermegauss(61); w = w / w.sum()
    def logp(par):
        d, t, s = par[:J], np.r_[par[J:J + 2], -par[J] * 0 - par[J:J + 2].sum()], par[-1]
        ct = np.concatenate(([0.], np.cumsum(t)))[pats]                     # 65536 x 8
        th = s * x                                                          # nodes
        num = pats[None] * (th[:, None, None] - d[None, None]) - ct[None]  # n x P x J
        lz = np.log(np.exp(np.arange(C)[None, None, :] * (th[:, None, None] - d[None, :, None])
                    - np.concatenate(([0.], np.cumsum(t)))[None, None, :]).sum(2))   # n x J
        ll = num.sum(2) - lz.sum(1)[:, None]
        return np.log(np.exp(ll).T @ w)                                     # P
    p0 = np.r_[delta, tau[:2], sigma]; l0 = logp(p0); pr = np.exp(l0); h = 1e-5; S = []
    for i in range(len(p0)):
        e = np.zeros_like(p0); e[i] = h; S.append((logp(p0 + e) - logp(p0 - e)) / (2 * h))
    S = np.array(S).T
    return (S * pr[:, None]).T @ S, float(pr.sum())

def main(out):
    I1, total = expected_information(); V = np.linalg.inv(N_CAL * I1)
    se = np.sqrt(np.diag(V)); se_tau3 = np.sqrt(np.array([1, 1]) @ V[J:J + 2, J:J + 2] @ np.array([1, 1]))
    z = norm.ppf(1 - A1 / (2 * (J + 3)))                                    # Bonferroni over 8 deltas + 3 taus
    d_lo, d_hi = delta - z * se[:J], delta + z * se[:J]
    t_se = np.r_[se[J:J + 2], se_tau3]; t_lo, t_hi = tau - z * t_se, tau + z * t_se
    # monotonicity check of endpoints (exact law, finite differences)
    mono = all(ends(r, d_hi, tau)[0] >= ends(r, delta, tau)[0] - 1e-9 and ends(r, delta, t_hi)[1] >= ends(r, delta, tau)[1] - 1e-9 for r in range(1, M))
    known = {r: E.exact_interval(r, list(range(J))) for r in range(M + 1)}
    union = {r: (ends(r, d_lo, t_lo)[0], ends(r, d_hi, t_hi)[1]) for r in range(M + 1)}
    grid = np.linspace(-4, 4, 801)
    cov_true = min(sum(p for r, p in enumerate(law(t, delta, tau)) if union[r][0] <= t <= union[r][1]) for t in grid)
    width = lambda iv: np.mean([iv[r][1] - iv[r][0] for r in range(1, M)])
    res = dict(method="NEW: monotone corner union of exact score-inversion intervals over a Bonferroni calibration box",
               alpha_box=A1, alpha_person=A2, N_calibration=N_CAL, pattern_probability_total=total, z_box=float(z),
               item_SE=dict(delta=se[:J].tolist(), tau=t_se.tolist()), monotonicity_verified=bool(mono),
               min_coverage_if_box_covers_truth_theta_m4_4=float(cov_true),
               repeated_calibration_lower_bound="(1-alpha_box)*(1-alpha_person) = 0.95; box coverage asymptotic (Wald, N=300)",
               mean_width_known_item_95=float(width(known)), mean_width_union=float(width(union)),
               intervals={str(r): [v if np.isfinite(v) else str(v) for v in union[r]] for r in union})
    Path(out).write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print({k: v for k, v in res.items() if k != "intervals"})

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "CALIBRATION_UNION_RSM.json")
