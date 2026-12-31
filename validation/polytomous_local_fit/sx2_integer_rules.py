"""Exact large-sample error rate of S-X2 under whole-number corrections, without simulation.

For random parameters of the PCM and the RSM the weights of the limit are computed at the true values. "used" is
cells - score groups - (sum of the weights). The rate of a rule m is P(limit > 5 % point of chi-square(cells - groups - m)).
Usage, from the repository root: PYTHONPATH=. python validation/polytomous_local_fit/sx2_integer_rules.py [CONFIGURATIONS]
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import chi2

from core import local_fit_models as models
from core.local_fit_statistics import score_distributions
from core.local_fit_sx2_reference import Reference, tail


def limit(curves, v):
    """Weights of the unpooled statistic for every item (scores 1 to S - 1, possible cells)."""
    z, w = models.grid(61)
    marginal = score_distributions(curves.probabilities(v, z))[0] @ w
    reference = Reference(dict(curves=curves, v=v, nodes=61), marginal)
    out = []
    for i in np.unique(np.linspace(0, curves.J - 1, 5).astype(int)):       # at most five items of a test
        pi = reference.conditional(i)[0]
        groups = [[[0, marginal[s] * pi[s, k], {(s, k)}] for k in range(pi.shape[1]) if pi[s, k] > 0] for s in range(1, len(pi) - 1)]
        out.append((sum(len(g) - 1 for g in groups), reference.weights(i, groups)))
    return out


def configuration(task):
    model, items, k, seed = task
    g = np.random.default_rng([seed, items, k, len(model) + (model == "RSM")])
    sd, spread, distance = np.exp(g.uniform(np.log(.4), np.log(2.5))), g.uniform(0, 2.5), g.uniform(.2, 1.5)
    steps = g.normal(0, distance, (items, k - 1))
    if model == "RSM":
        steps = np.repeat(steps[:1], items, 0)
    d = -np.cumsum(steps - steps.mean(1, keepdims=True) + g.normal(0, spread, (items, 1)), 1)
    curves = models.Curves(model, [k] * items)
    if model == "PCM":
        v = np.r_[np.log(sd), d.ravel()]
    else:
        c = d[:, -1] / (k - 1)
        v = np.r_[np.log(sd), c, d[0, :-1] - np.arange(1, k - 1) * c[0]]
    rows = []
    for free, a in limit(curves, v):
        size = [tail(chi2.isf(.05, free - m), a) if free - m > 0 else np.nan for m in (0, 1, k - 1, k, k + 1)]
        rows.append([free - a.sum(), a.min(), *size])
    return rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print("used: smallest, median, largest; error rate of the nominal 5 % test: smallest - largest over items and configurations")
    print("model items K   used               m = 0        m = 1        m = K - 1    m = K        m = K + 1    smallest weight")
    with Pool() as pool:
        for model in ("RSM", "PCM"):
            for items in (3, 5, 10, 20, 40):
                for k in (3, 5):
                    r = np.array(sum(pool.map(configuration, [(model, items, k, s) for s in range(max(n // max(items // 10, 1), 8))], chunksize=4), []))
                    u = r[:, 0]
                    print(f"{model:5} {items:5} {k}   {u.min():.2f} {np.median(u):.2f} {u.max():.2f}     " +
                          "  ".join(f"{np.nanmin(c):.3f}-{np.nanmax(c):.3f}" for c in r[:, 2:].T) + f"  {r[:, 1].min():.1e}", flush=True)
