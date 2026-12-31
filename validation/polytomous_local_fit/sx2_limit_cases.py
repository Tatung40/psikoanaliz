"""Writes the cases for sx2_limit.R and sx2_conditional.R: responses, pooled cells and the results of the application.

Usage, from the repository root: PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_limit_cases.py FOLDER
"""
import csv
import sys
from pathlib import Path

import numpy as np

import sx2_simulation as simulation
from core import local_fit_models as models
from core import local_fit_statistics as statistics
from core.local_fit_sx2_conditional import test
from core.local_fit_sx2_reference import Reference, tail

CASES = dict(rsm=("RSM", 4, 4, 1500, "centred", 1.), pcm=("PCM", 5, 3, 800, "skewed", 1.4), mixed=("PCM", 4, 0, 2000, "spread", .7))

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for name, (model, items, k, persons, shape, sd) in CASES.items():
        g = np.random.default_rng(20270106)
        curves, v = simulation.truth(model, items, k, shape, sd)
        x = np.column_stack([(g.random(persons)[:, None] > p.cumsum(1)[:, :-1]).sum(1) for p in curves.probabilities(v, g.normal(size=persons))])
        fit = models.fit(x.astype(float), model, curves.K)
        z, w = models.grid(fit["nodes"])
        rows = statistics.sx2(x.astype(float), fit["curves"].probabilities(fit["v"], z), w, np.zeros(items))
        reference = Reference(fit, np.bincount(x.sum(1), minlength=int(curves.K.sum()) - items + 1))
        p, _, values = test(x, model, curves.K, [r["groups"] for r in rows], 1, 20000, 4)
        hit = values >= np.array([r["stat"] for r in rows]) - 1e-9 * (1 + np.array([r["stat"] for r in rows]))
        se = hit.reshape(50, 400, -1).mean(1).std(0, ddof=1) / 50 ** .5
        with open(folder / f"{name}_x.csv", "w", newline="") as file:
            csv.writer(file).writerows(x.tolist())
        with open(folder / f"{name}_cells.csv", "w", newline="") as file, open(folder / f"{name}_result.csv", "w", newline="") as other:
            cells, result = csv.writer(file), csv.writer(other)
            cells.writerow(["item", "cell", "score", "category"])
            result.writerow(["item", "quantity", "value"])
            result.writerow([0, "loglik", repr(float(fit["loglik"]))])
            for i, r in enumerate(rows):
                a = reference.weights(i, r["groups"])
                for c, cell in enumerate([c for q in r["groups"] for c in q]):
                    cells.writerows([i + 1, c + 1, s, m] for s, m in sorted(cell[2]))
                result.writerow([i + 1, "stat", repr(float(r["stat"]))])
                result.writerow([i + 1, "p", repr(tail(r["stat"], a))])
                result.writerows([i + 1, q, repr(float(value[i]))] for q, value in (("p_conditional", p), ("se_conditional", se)))
                result.writerows([i + 1, "weight", repr(float(t))] for t in a)
