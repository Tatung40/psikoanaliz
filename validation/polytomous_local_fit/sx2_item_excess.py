"""Diagnosis after the confirmation runs: the four designs in which a single item exceeded the registered limit.

Repeats every design with the registered seed and with a new seed, and compares the variance of S-X2 with the variance of its
limit. For known parameters a Pearson statistic with k cells and expected frequencies E has the variance
2 (k - 1) + sum 1/E - (k^2 + 2k - 2) / N, so cells with small expected frequencies add to it. Not part of the decision.
Usage, from the repository root: PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_item_excess.py
"""
from multiprocessing import Pool

import numpy as np

import sx2_simulation as simulation
from core import local_fit_models as models
from core import local_fit_statistics as statistics

DESIGNS = [(m, j, k, n, "centred", 1., 0.) for m, j, k, n in (("RSM", 4, 5, 1000), ("PCM", 4, 5, 1000), ("RSM", 10, 3, 1000), ("PCM", 10, 3, 5000))]


def cells(design):
    """cells - groups, predicted excess of the variance, cells with E < 2 and E < 5, for every item at the true parameters."""
    curves, v = simulation.truth(*design[:3], *design[4:6])
    z, w = models.grid(61)
    P = curves.probabilities(v, z)
    total, rest = statistics.score_distributions(P)
    out = []
    for i, k in enumerate(curves.K):
        E = statistics.expected_by_score(P, w, i, total, rest) * (total @ w)[:, None] * design[3]
        groups = [np.array([c[1] for c in g]) for g in statistics.pool(E, E, k - 1, len(total) - k, statistics.MIN_EXPECTED)]
        e = np.concatenate(groups)
        out.append((len(e) - len(groups), (1 / e).sum() - sum((len(g) ** 2 + 2 * len(g) - 2) / g.sum() for g in groups), (e < 2).sum(), (e < 5).sum()))
    return np.array(out)


if __name__ == "__main__":
    with Pool() as pool:
        for design in DESIGNS:
            c = cells(design)
            print(design, "\n cells-groups", c[:, 0].astype(int), "\n predicted variance ratio", (1 + c[:, 1] / (2 * c[:, 0])).round(3),
                  "\n cells E<2", c[:, 2].astype(int), "E<5", c[:, 3].astype(int), flush=True)
            for seed in (20270101, 991):
                r = np.array(pool.map(simulation.sample, [(design, seed, n) for n in range(3000)], chunksize=5))
                r = r[np.isfinite(r[:, 0, 3])]
                print(" seed", seed, "rate", (r[:, :, 3] < .05).mean(0).round(3),
                      "var ratio", ((r[:, :, 0] - r[:, :, 2]).var(0) / (2 * r[:, :, 2].mean(0))).round(3), flush=True)
