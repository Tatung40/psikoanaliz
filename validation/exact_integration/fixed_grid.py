"""Error of the fixed Gauss-Hermite grid in multidimensional scores, and how far it moves the item estimates (simulated data).
Usage: python validation/exact_integration/fixed_grid.py 2PL 40 2.2"""
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

from core import irt_multidim as D
from core import irt_multidim_modes as M


def run(model, J, slope, nodes=(9, 15, 21, 38), N=300):
    g = np.random.default_rng(5); pattern = np.zeros((J, 2), bool); pattern[:J // 2, 0] = True; pattern[J // 2:, 1] = True
    t = g.multivariate_normal([0, 0], [[1, .5], [.5, 1]], N); a = pattern * g.uniform(.8 * slope, 1.2 * slope, (J, 1)); b = np.tile(np.linspace(-1.8, 1.8, J // 2), 2)
    if model == "2PL":
        x = (g.random((N, J)) < expit(t @ a.T - a.sum(1) * b)) * 1
    else:
        x = (g.random((N, J, 1)) < expit((t @ a.T)[:, :, None] - a.sum(1)[:, None] * (b[:, None] * .5 + np.array([-.8, 0, .8])))).sum(2)
    x = pd.DataFrame(x, columns=[f"I{j}" for j in range(J)]); key = "slopes" if model == "2PL" else "discrimination"; rows, slopes = [], {}
    for n in nodes:
        out = D.fit(x, model, pattern, correlated=True, n_quadpts=n, tol=1e-5, max_iter=800); old = D.report(out)["tables"]["EAP"]
        (_, _, mean, cov, logm, _), _ = M.persons(out); sd = np.sqrt(np.einsum("nqq->nq", cov)); slopes[n] = out["fit"].model.parameters[key][pattern]
        error = abs(old[["F1", "F2"]].to_numpy() - mean); spread = old[["Posterior_SD_F1", "Posterior_SD_F2"]].to_numpy()
        rows.append(dict(model=model, items=J, slope=slope, nodes=n, EAP_error=error.max(), persons_above_0_01=int((error.max(1) > .01).sum()), SD_error=abs(spread - sd).max(),
                         SD_relative=abs(spread / sd - 1).max(), logL_error=out["fit"].log_likelihood - logm.sum()))
    return pd.DataFrame(rows).assign(largest_slope_change=[abs(slopes[n] - slopes[nodes[-1]]).max() for n in nodes])


if __name__ == "__main__":
    print(run(sys.argv[1], int(sys.argv[2]), float(sys.argv[3])).round(4).to_csv(index=False, header=len(sys.argv) < 5), end="")
