"""Exact (simulation-free) frequentist law of RSM person intervals at the registered frozen point.

With item parameters known, the RSM is a one-parameter exponential family in theta with sufficient
statistic R = sum of observed category scores, so every person procedure (MLE, MAP, EAPsum) is a function
of R and its coverage C(theta) = sum_r P_theta(R=r) 1{theta in I(r)} is computed exactly, for every theta.
"""
import json, hashlib, sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
ROOT = Path(__file__).resolve().parents[2]
src = json.loads((ROOT / "validation/rsm_se/EVIDENCE.json").read_text())
raw = src["files"]["point.json"].encode(); assert hashlib.sha256(raw).hexdigest() == src["sha256"]["point.json"]
P = json.loads(raw); delta = np.array(P["delta"]); tau = np.array(P["tau"]); sigma = P["sigma"]; C = len(tau) + 1
ALPHA, Z = 0.05, 1.959963984540054

def law(theta, items):
    """Exact P(R=r | theta) for the observed items (convolution of category laws, log-stable)."""
    k = np.arange(C); ctau = np.concatenate(([0.], np.cumsum(tau)))
    dist = np.array([1.0])
    for j in items:
        e = k * (theta - delta[j]) - ctau; p = np.exp(e - e.max()); p /= p.sum(); dist = np.convolve(dist, p)
    return dist

def moments(theta, items):
    d = law(theta, items); r = np.arange(len(d)); m = d @ r; return m, d @ (r - m) ** 2

def tail_ge(theta, r, items): return law(theta, items)[r:].sum()
def tail_le(theta, r, items): return law(theta, items)[:r + 1].sum()

def exact_interval(r, items, lo_r=0, hi_r=None):
    """Equal-tailed exact inversion on the law of R truncated to [lo_r, hi_r] (MLR => coverage >= 1-alpha)."""
    hi_r = (C - 1) * len(items) if hi_r is None else hi_r
    def cond(theta, f):
        d = law(theta, items)[lo_r:hi_r + 1]; return f(d / d.sum())
    L = -np.inf if r == lo_r else brentq(lambda t: cond(t, lambda d: d[r - lo_r:].sum()) - ALPHA / 2, -40, 40, xtol=1e-13)
    U = np.inf if r == hi_r else brentq(lambda t: cond(t, lambda d: d[:r - lo_r + 1].sum()) - ALPHA / 2, -40, 40, xtol=1e-13)
    return L, U

def mle(r, items): return brentq(lambda t: moments(t, items)[0] - r, -40, 40, xtol=1e-14)
def map_(r, items): return brentq(lambda t: moments(t, items)[0] + t / sigma**2 - r, -40, 40, xtol=1e-14)
def eapsum(r, items, n=4001):
    g = np.linspace(-12 * sigma, 12 * sigma, n); w = np.exp(-0.5 * (g / sigma) ** 2) * np.array([law(t, items)[r] for t in g])
    w /= w.sum(); m = w @ g; return m, np.sqrt(w @ (g - m) ** 2)

def intervals(items, method, lo_r, hi_r):
    out = {}
    for r in range(lo_r, hi_r + 1):
        if method == "MLE_Wald":
            t = mle(r, items); s = 1 / np.sqrt(moments(t, items)[1]); out[r] = (t - Z * s, t + Z * s)
        elif method == "MAP_curvature":
            t = map_(r, items); s = 1 / np.sqrt(moments(t, items)[1] + 1 / sigma**2); out[r] = (t - Z * s, t + Z * s)
        elif method == "EAPsum_SD":
            m, s = eapsum(r, items); out[r] = (m - Z * s, m + Z * s)
        else:
            out[r] = exact_interval(r, items, lo_r, hi_r)
    return out

def coverage(items, iv, lo_r, hi_r, grid):
    """Exact conditional coverage P(theta in I(R) | lo_r <= R <= hi_r) on a grid plus every breakpoint."""
    pts = [x for a, b in iv.values() for x in (a, b) if np.isfinite(x)]
    th = np.unique(np.concatenate([grid] + [np.array(pts) + e for e in (-1e-9, 1e-9)]))
    cov = []
    for t in th:
        d = law(t, items)[lo_r:hi_r + 1]; d = d / d.sum()
        cov.append(sum(p for r, p in zip(range(lo_r, hi_r + 1), d) if iv[r][0] <= t <= iv[r][1]))
    cov = np.array(cov); reg = (th >= -4) & (th <= 4)
    return dict(inf_all_theta=float(cov.min()), argmin=float(th[cov.argmin()]), min_registered_m4_4=float(cov[reg].min()),
                max_registered=float(cov[reg].max()), mean_registered=float(cov[reg].mean()))

def main(out):
    J = len(delta); full = list(range(J)); M = (C - 1) * J
    partial = [[j for j in range(J) if j not in range(i, J, 3)] for i in range(4)]   # registered patterns (rsm_compare.py)
    grid = np.linspace(-6, 6, 2401); res = {}
    scopes = {"complete_nonextreme": (full, 1, M - 1), "complete_extreme": (full, None, None), "complete_all": (full, 0, M)}
    for i, it in enumerate(partial): scopes[f"partial_pattern_{i}"] = (it, 0, (C - 1) * len(it))
    for name, (items, lo, hi) in scopes.items():
        res[name] = {}
        for method in ("exact_inversion", "MLE_Wald", "MAP_curvature", "EAPsum_SD"):
            if name == "complete_extreme":
                if method == "MLE_Wald": continue
                lo_, hi_ = 0, M
                if method == "exact_inversion":     # invert the exact conditional law of R given R in {0, M}
                    lg = lambda t: np.log(law(t, items)[M]) - np.log(law(t, items)[0])   # logit P(R=M | extreme)
                    lgt = lambda q: np.log(q / (1 - q))
                    ivx = {0: (-np.inf, brentq(lambda t: lg(t) - lgt(1 - ALPHA / 2), -40, 40, xtol=1e-13)),
                           M: (brentq(lambda t: lg(t) - lgt(ALPHA / 2), -40, 40, xtol=1e-13), np.inf)}
                else:
                    iv = intervals(items, method, lo_, hi_); ivx = {r: iv[r] for r in (0, M)}
                th = np.unique(np.concatenate([grid] + [np.array([x for ab in ivx.values() for x in ab if np.isfinite(x)]) + e for e in (-1e-9, 1e-9)]))
                cov = []
                for t in th:
                    d = law(t, items); w = np.array([d[0], d[M]]); w /= w.sum()
                    cov.append(w[0] * (ivx[0][0] <= t <= ivx[0][1]) + w[1] * (ivx[M][0] <= t <= ivx[M][1]))
                cov = np.array(cov); reg = (th >= -4) & (th <= 4)
                res[name][method] = dict(inf_all_theta=float(cov.min()), min_registered_m4_4=float(cov[reg].min()),
                                         intervals={str(r): [x if np.isfinite(x) else ("-inf" if x<0 else "inf") for x in map(float, ivx[r])] for r in ivx})
                continue
            if method == "MLE_Wald" and (lo == 0):
                lo2, hi2 = lo + 1, hi - 1; ivm = intervals(items, method, lo2, hi2)
                res[name][method] = coverage(items, ivm, lo2, hi2, grid) | {"note": "conditional on nonextreme R (MLE undefined at extremes)"}
                continue
            iv = intervals(items, method, lo, hi) if method != "exact_inversion" else {r: exact_interval(r, items, lo, hi) for r in range(lo, hi + 1)}
            res[name][method] = coverage(items, iv, lo, hi, grid)
            if method == "exact_inversion": res[name][method]["intervals"] = {str(r): [x if np.isfinite(x) else ("-inf" if x<0 else "inf") for x in map(float, iv[r])] for r in iv}
    Path(out).write_text(json.dumps(dict(point_sha256=hashlib.sha256(raw).hexdigest(), alpha=ALPHA, sigma=sigma, J=J, C=C,
        partial_patterns=partial, results=res), indent=1, allow_nan=False, default=str) + "\n")
    for n, v in res.items():
        print(n, {m: round(x["inf_all_theta"], 4) for m, x in v.items()})

if __name__ == "__main__":
    o = sys.argv[1] if len(sys.argv) > 1 else "EXACT_RSM_PERSON.json"; main(o); marginal(o)

def marginal(out):
    """Exact known-item marginal coverage under the registered latent N(0, sigma^2) (Gauss-Hermite 201)."""
    from numpy.polynomial.hermite_e import hermegauss
    x, w = hermegauss(201); th = sigma * x; w = w / w.sum(); J = len(delta); M = (C - 1) * J; full = list(range(J)); res = {}
    for method in ("MLE_Wald", "MAP_curvature", "EAPsum_SD", "exact_inversion"):
        lo, hi = (1, M - 1) if method == "MLE_Wald" else (0, M)
        iv = intervals(full, method, lo, hi) if method != "exact_inversion" else {r: exact_interval(r, full, lo, hi) for r in range(lo, hi + 1)}
        c = []
        for t in th:
            d = law(t, full)[lo:hi + 1]; d = d / d.sum(); c.append(sum(p for r, p in zip(range(lo, hi + 1), d) if iv[r][0] <= t <= iv[r][1]))
        res[method] = dict(marginal=float(np.dot(w, c)), tail_le_m2=float(np.dot(w[th <= -2 * sigma], np.array(c)[th <= -2 * sigma]) / w[th <= -2 * sigma].sum()),
                           tail_ge_2=float(np.dot(w[th >= 2 * sigma], np.array(c)[th >= 2 * sigma]) / w[th >= 2 * sigma].sum()))
    d = json.loads(Path(out).read_text()); d["known_item_marginal_N0sigma"] = res; Path(out).write_text(json.dumps(d, indent=1, allow_nan=False) + "\n")
    print(json.dumps(res, indent=0))
