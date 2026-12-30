"""S-X2 of the application in the shortest design of Kang and Chen (2008): 5 items, 5 categories, data from the fitted model.

For every count m of item parameters: the share of p < .05 with  df = cells - score groups - m.  The application uses m = K = 5.
"used" is the mean of  cells - score groups - S-X2.  Standard errors over samples in brackets.
Usage, from the repository root: PYTHONPATH=. python validation/polytomous_local_fit/kang_chen_design.py [SAMPLES]
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import chi2

from core import local_fit_models as models
from core import local_fit_statistics as statistics

ITEMS, K = 5, 5
MEANS = np.array([-1.5, -.5, .5, 1.5])


def sample(task):
    seed, persons, model = task
    g = np.random.default_rng([seed, persons])
    steps = g.normal(MEANS, .5, (ITEMS, K - 1))
    if model == "RSM":                                     # one set of steps for all items, a location for every item
        common = g.normal(MEANS, .5)
        steps = steps.mean(1, keepdims=True) + common - common.mean()
    slope = np.exp(g.normal(0, .5, ITEMS)) if model == "GPCM" else np.ones(ITEMS)
    theta, x = g.normal(size=persons), np.empty((persons, ITEMS))
    for j in range(ITEMS):
        e = np.c_[np.zeros(persons), np.cumsum(slope[j] * (theta[:, None] - steps[j]), 1)]
        p = np.exp(e - e.max(1, keepdims=True))
        x[:, j] = (g.random(persons)[:, None] > np.cumsum(p / p.sum(1, keepdims=True), 1)[:, :-1]).sum(1)
    fit = models.fit(x, model, [K] * ITEMS)
    z, w = models.grid(fit["nodes"])
    rows = statistics.sx2(x, fit["curves"].probabilities(fit["v"], z), w, [K] * ITEMS)
    return [(r["stat"], r["df"] + K) for r in rows]


if __name__ == "__main__":
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    print("model persons   used        " + "".join(f"m = {m}          " for m in range(K + 2)).rstrip())
    for model in ("RSM", "PCM", "GPCM"):
        for persons in (1000, 5000):
            with Pool() as pool:
                stat, free = np.moveaxis(np.array(pool.map(sample, [(r, persons, model) for r in range(samples)], chunksize=5)), 2, 0)
            assert np.isfinite(stat).all()
            cells = [free - stat] + [chi2.sf(stat, free - m) < .05 for m in range(K + 2)]
            text = [f"{c.mean():.{2 if i == 0 else 3}f} ({c.mean(1).std(ddof=1) / samples ** .5:.{2 if i == 0 else 3}f})" for i, c in enumerate(cells)]
            print(f"{model:5} {persons:7}   " + "  ".join(text), flush=True)
