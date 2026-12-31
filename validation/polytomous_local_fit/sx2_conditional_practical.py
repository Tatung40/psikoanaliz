"""Practical criteria of SX2_CONDITIONAL_TEST.md: spread of p over the seeds of the chain, and the running time.

The protocol names the limits (.012 and 30 s) but not the data; fixed before the first run: the three data sets of sx2_limit_cases.py,
1000 seeds, largest standard deviation of the 13 items; PCM and RSM with 40 items, five categories and 5000 persons.
Second registration: the same data sets and four new ones, 300 seeds, same limits. Its seeds 20280401 to 20280700 were not new: the
first registration had used 20280201 to 20281200. Both records belong to their commits (SX2_CONDITIONAL_TEST.md, sections 8 to 10).
Third registration: the same seven data sets, the item p-values and the common p, 300 streams with the entropy
[20290601, data set, number]; it belongs to the commit 78bd795e (sections 13 and 14).
Fourth registration (this script): the same with the kernel of section 15 and the entropy [20301004, data set, number]. The time
is measured three times and the longest one counts. No earlier run used an entropy of this form with these first numbers.
Usage: PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_conditional_practical.py OUTPUT.csv.gz
OUTPUT.csv.gz: p of every stream (data set, number, p of the items, common p).
"""
import gzip
import platform
import sys
import time
from multiprocessing import Pool

import numpy as np

import sx2_simulation as simulation
from core import local_fit_models as models
from core import local_fit_statistics as statistics
from core.local_fit_sx2_conditional import STEPS, length, test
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
    case, seed = task
    p, common, _ = test(*case, seed)
    return np.r_[p, common]


if __name__ == "__main__":
    seeds, worst, lines = 300, (0, 0), []
    print(f"Python {platform.python_version()}, numpy {np.__version__}, {platform.machine()}, one process per time measurement")
    print(f"{seeds} streams; {length(9)} tables below 10 items, else {length(10)}; {STEPS} moves between them")
    for model in ("PCM", "RSM"):
        case = data(model, 40, 5, 5000, "centred", 1.)
        seconds = []
        for run in range(3):
            start = time.perf_counter()
            test(*case, [20301005, run])
            seconds.append(time.perf_counter() - start)
        print(f"{model}, 40 items, 5 categories, 5000 persons: {', '.join(f'{t:.1f}' for t in seconds)} s ({'holds' if max(seconds) <= 30 else 'FAILS'}: limit 30 s)", flush=True)
    with Pool() as pool:
        for at, (name, design) in enumerate({**CASES, **NEW}.items()):
            case = data(*design)
            p = np.array(pool.map(one, [(case, [20301004, at, s]) for s in range(seeds)], chunksize=5))
            sd = p.std(0, ddof=1)
            error = np.sqrt(np.maximum(((p - p.mean(0)) ** 4).mean(0) - sd ** 4, 0) / seeds) / (2 * np.maximum(sd, 1e-12))
            worst = max(worst, (sd.max(), error[sd.argmax()]))
            lines += [f"{name},{s}," + ",".join(f"{v:.6g}" for v in row) for s, row in enumerate(p)]
            print(f"{name}: mean p", p.mean(0).round(4), "standard deviation over the seeds", sd.round(5), "standard error of it at most", error.max().round(5), "(last: common p)", flush=True)
    print(f"largest standard deviation {worst[0]:.5f}, standard error {worst[1]:.5f} ({'holds' if worst[0] <= .012 else 'FAILS'}: limit .012)")
    with open(sys.argv[1], "wb") as f, gzip.GzipFile("", "wb", mtime=0, fileobj=f) as g:
        g.write(("\n".join(lines) + "\n").encode())
