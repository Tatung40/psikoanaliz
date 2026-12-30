"""Practical criteria of SX2_CONDITIONAL_TEST.md: spread of p over the seeds of the chain, and the running time.

The protocol names the limits (.012 and 30 s) but not the data; fixed before the first run: the three data sets of sx2_limit_cases.py,
1000 seeds, largest standard deviation of the 13 items; PCM and RSM with 40 items, five categories and 5000 persons.
Second registration ("second"): the same data sets and four new ones, 300 new seeds, same limits.
Usage: PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_conditional_practical.py [second]
"""
import sys
import time
from multiprocessing import Pool

import numpy as np

import sx2_simulation as simulation
from core import local_fit_models as models
from core import local_fit_statistics as statistics
from core.local_fit_sx2_conditional import test
from sx2_limit_cases import CASES

NEW = dict(short=("RSM", 3, 5, 400, "centred", 1.2), middle=("PCM", 6, 4, 1000, "spread", 1.), large=("RSM", 8, 3, 3000, "skewed", .8),
           long=("PCM", 12, 4, 1500, "centred", 1.))


def data(model, items, k, persons, shape, sd):
    g = np.random.default_rng(20270106)
    curves, v = simulation.truth(model, items, k, shape, sd)
    x = np.column_stack([(g.random(persons)[:, None] > p.cumsum(1)[:, :-1]).sum(1) for p in curves.probabilities(v, g.normal(size=persons))])
    fit = models.fit(x.astype(float), model, curves.K)
    z, w = models.grid(fit["nodes"])
    return x, model, curves.K, [r["groups"] for r in statistics.sx2(x.astype(float), fit["curves"].probabilities(fit["v"], z), w, np.zeros(items))]


def one(task):
    case, seed, chain = task
    return test(*case, seed, *chain)[0]


if __name__ == "__main__":
    second = sys.argv[1:] == ["second"]
    first, seeds, worst = 20280401 if second else 20280201, 300 if second else 1000, 0
    chain = (None, 2) if second else (2000, 4)
    print(f"{seeds} seeds; tables and moves between them:", ("8000 below 10 items, else 4000", 2) if second else chain)
    with Pool() as pool:
        for name, design in {**CASES, **(NEW if second else {})}.items():
            case = data(*design)
            p = np.array(pool.map(one, [(case, s, chain) for s in range(first, first + seeds)], chunksize=5))
            worst = max(worst, p.std(0, ddof=1).max())
            print(f"{name}: mean p", p.mean(0).round(4), "standard deviation over the seeds", p.std(0, ddof=1).round(5), flush=True)
    print(f"largest standard deviation {worst:.5f} ({'holds' if worst <= .012 else 'FAILS'}: limit .012)")
    for model in ("PCM", "RSM"):
        case = data(model, 40, 5, 5000, "centred", 1.)
        start = time.perf_counter()
        test(*case, 1, *chain)
        seconds = time.perf_counter() - start
        print(f"{model}, 40 items, 5 categories, 5000 persons: {seconds:.1f} s ({'holds' if seconds <= 30 else 'FAILS'}: limit 30 s)", flush=True)
