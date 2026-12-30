"""Follow-up of the largest difference between base R and the application (SX2_CONDITIONAL_TEST.md, section 8): p of item 4 of the data
set "mixed" over many chains, with the moves of the application and with the moves of sx2_conditional.R (one pair of items per move).

Usage: PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_conditional_chains.py
"""
from multiprocessing import Pool

import numpy as np

import sx2_conditional_practical as practical
from core import local_fit_sx2_conditional as conditional
from sx2_limit_cases import CASES

OWN = conditional.Tables


class Pairs(OWN):
    def exchange(self):
        items = self.rng.permutation(self.J)[:2]
        part = self.x[items]
        here, there = self._same(part.sum(0, dtype=np.int16))
        part[:, here] = part[:, there]
        self.x[items] = part


def run(task):
    pairs, seed, tables, steps = task
    conditional.Tables = Pairs if pairs else OWN
    x, model, K, pools = practical.data(*CASES["mixed"])
    values = conditional.test(x, model, K, pools, seed, tables, steps)[1][:, 3]
    observed = conditional.Statistic(x.sum(1), K, pools)(x.T)[3]
    hit = (values >= observed - 1e-9 * (1 + observed)).astype(float)
    d = hit - hit.mean()
    return hit.mean(), [(d[k:] * d[:-k]).mean() / hit.var() for k in (1, 2, 3, 5, 10, 50)]


if __name__ == "__main__":
    with Pool() as pool:
        for name, tasks in (("moves of the application, 20000 tables", [(False, s, 20000, 4) for s in [*range(1, 19), *range(200, 214), *range(501, 519)]]),
                            ("moves of the R script, 5000 tables", [(True, s, 5000, 8) for s in range(100, 124)])):
            r = pool.map(run, tasks, chunksize=1)
            p = np.array([a[0] for a in r])
            print(f"{name}: {len(p)} chains, mean {p.mean():.4f}, standard deviation {p.std(ddof=1):.4f}, standard error {p.std(ddof=1) / len(p) ** .5:.4f}, "
                  f"smallest {p.min():.4f}, largest {p.max():.4f}, first chain {p[0]:.4f}")
            print("  autocorrelation of 'S-X2 not below the observed value', lags 1 2 3 5 10 50:", np.mean([a[1] for a in r], 0).round(3), flush=True)
