"""RSM identification proof support: free-parameter count and Jacobian rank of the marginal pattern
log-probabilities, with and without the origin tau_1 = 0, at a deterministic interior point."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from core.python_mirt_dif_rsm import RSMLikelihood


def pattern_logp(L, x, tau1=0.0):
    out = []; kk = np.arange(L.K); th = L.z
    tau = np.r_[tau1, x[L.step]]; cum = np.r_[0.0, np.cumsum(tau)]
    for gi, g in enumerate(L.scope):
        pat, _ = L.data[g]; mu, sd = (x[L.lat[g][0]], x[L.lat[g][1]]) if gi else (0.0, 1.0)
        lw = L.logw - 0.5 * ((th - mu) / sd) ** 2 - np.log(sd) + 0.5 * th ** 2; lw -= logsumexp(lw)
        lps = [(lambda e: e - logsumexp(e, axis=1, keepdims=True))(np.outer(th, kk) - x[L.loc[g, j]] * kk - cum) for j in range(L.J)]
        out.append(logsumexp(sum(lp[:, pat[:, j]].T for j, lp in enumerate(lps)) + lw, axis=1))
    return np.concatenate(out)


def jacobian_rank(f, x, h=1e-6):
    J = np.column_stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])
    s = np.linalg.svd(J, compute_uv=False); return int((s > s[0] * 1e-9).sum()), s


def main(data, out):
    o = pd.read_csv(data); items = [c for c in o.columns if c != "G3"]
    y = o[items].to_numpy(int); g = o.G3.map({"R": "reference", "F0": "F0", "F1": "F1"}).to_numpy()
    L = RSMLikelihood(y, g, ["reference", "F0", "F1"], {6, 7}, 4)
    rng = np.random.default_rng(20261219); x = L.start() + rng.normal(0, .3, len(L.keys))
    for gname in ("F0", "F1"): x[L.lat[gname][1]] = abs(x[L.lat[gname][1]]) + .5
    r_fixed, s_fixed = jacobian_rank(lambda v: pattern_logp(L, v), x)
    # tau_1 free in addition: rank must stay equal (one null direction = the location/step shift)
    xf = np.r_[x, 0.2]; r_free, s_free = jacobian_rank(lambda v: pattern_logp(L, v[:-1], tau1=v[-1]), xf)
    # explicit shift: b_j + d for every location slot, tau_v - d for all v (tau_1 included) leaves all probabilities unchanged
    d = 0.37; xs = x.copy(); xs[[i for i, k in enumerate(L.keys) if k[0] == "b"]] += d; xs[L.step] -= d
    shift = float(np.abs(pattern_logp(L, xs, tau1=-d) - pattern_logp(L, x)).max())
    res = dict(free_parameters=len(L.keys), expected=12 + (4 - 2) + 2 * 2, rank_with_origin=r_fixed, rank_with_tau1_free=r_free,
               columns_with_tau1_free=len(xf), shift_invariance_max_abs=shift, smallest_singular_with_origin=float(s_fixed[-1] / s_fixed[0]))
    res["identified"] = bool(res["free_parameters"] == res["expected"] == r_fixed and r_free == r_fixed and shift < 1e-12)
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
