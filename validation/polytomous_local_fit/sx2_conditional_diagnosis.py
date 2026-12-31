"""Error sources of the weighted chi-square p-value in the four designs that failed the registered criterion for single items.

For every simulated data set the critical value of a rule depends only on the sufficient statistics. The share of the
conditional chain above it is therefore an unbiased estimate of the error rate of the rule with a much smaller Monte Carlo
error than one decision per data set. Rules at the nominal 5 % level:
  limit     : weighted chi-square of core.local_fit_sx2_reference
  variance  : the same after matching the finite-sample variance, which small expected frequencies increase
  known     : limit for known parameters, tables drawn from the true multinomial distributions (no estimation at all)
Usage: PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_conditional_diagnosis.py [DATA SETS]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, binom

import sx2_simulation as simulation
from core import local_fit_models as models
from core import local_fit_statistics as statistics
from core.local_fit_sx2_conditional import Draws, Statistic, Tables
from core.local_fit_sx2_reference import Reference, tail

DESIGNS = [(m, j, k, n, "centred", 1., 0.) for m, j, k, n in (("RSM", 4, 5, 1000), ("RSM", 10, 3, 1000), ("PCM", 4, 5, 1000), ("PCM", 10, 3, 5000))]
SEED, TABLES = 20270201, 500


def critical(a, alpha=.05):
    m, s = a.sum(), np.sqrt(2 * (a ** 2).sum())
    return brentq(lambda x: tail(x, a) - alpha, m, m + 6 * s, xtol=1e-6)


def excess(groups):
    """Fourth-cumulant part of the variance of a Pearson statistic: sum 1/E - sum (k^2 + 2k - 2) / N over the score groups."""
    return sum(1 / c[1] for g in groups for c in g) - sum((len(g) ** 2 + 2 * len(g) - 2) / sum(c[1] for c in g) for g in groups)


def one(task):
    design, number = task
    model, items, k, persons, shape, sd, _ = design
    g = np.random.default_rng([SEED, number, items, k, persons, int(model == "RSM")])
    curves, v = simulation.truth(model, items, k, shape, sd)
    x = np.column_stack([(g.random(persons)[:, None] > p.cumsum(1)[:, :-1]).sum(1) for p in curves.probabilities(v, g.normal(size=persons))])
    try:
        fit = models.fit(x.astype(float), model, curves.K)
        z, w = models.grid(fit["nodes"])
        rows = statistics.sx2(x.astype(float), fit["curves"].probabilities(fit["v"], z), w, [0] * items)
        reference = Reference(fit, rows[0]["observed"].sum(1))
        weights = [reference.weights(i, r["groups"]) for i, r in enumerate(rows)]
    except (ValueError, TypeError):
        return None
    pools = [r["groups"] for r in rows]
    c = np.array([critical(a) for a in weights])
    m = np.array([a.sum() for a in weights])
    ratio = np.array([1 + excess(p) / (2 * (a ** 2).sum()) for p, a in zip(pools, weights)])
    statistic, chain, values = Statistic(x.sum(1), curves.K, pools), Tables(x, model, Draws([SEED, number])), []
    for _ in range(TABLES):
        chain.move(2)
        values.append(statistic(chain.x))
    values = np.array(values)
    # known parameters: the same score distribution, cells from the true expected frequencies
    P = curves.probabilities(v, z)
    total, rest = statistics.score_distributions(P)
    N, known = rows[0]["observed"].sum(1), []
    for i in range(items):
        pi = statistics.expected_by_score(P, w, i, total, rest)
        pi = pi / pi.sum(1, keepdims=True)
        E = pi * N[:, None]
        cells = [cell for q in statistics.pool(E, E, curves.K[i] - 1, len(E) - curves.K[i]) for cell in q]
        A = np.zeros((len(cells),) + E.shape)
        for n, (_, _, members) in enumerate(cells):
            for s, code in members:
                A[n, s, code] = 1
        share = (A * pi).sum(2)
        e = share @ N
        a = np.linalg.eigvalsh((np.diag(e) - (share * N) @ share.T) / np.sqrt(np.outer(e, e)))
        O = np.stack([g.multinomial(int(N[s]), pi[s], TABLES) for s in range(len(E))], 1)
        q = ((O.reshape(TABLES, -1) @ A.reshape(len(cells), -1).T - e) ** 2 / e).sum(1)
        known.append((q > critical(a[a > 1e-9])).mean())
    return np.array([(values > c).mean(0), (values > m + (c - m) * np.sqrt(ratio)).mean(0), known, values.mean(0) / m, values.var(0) / (2 * np.array([(a ** 2).sum() for a in weights])), ratio])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 160
    archive = {tuple(t["design"]): t["limit"]["0.05"] for t in json.loads((Path(__file__).parent / "sx2_confirmation/A.json").read_text())}
    stage = list(archive)
    allowed = lambda items: max(y for y in range(150, 210) if beta.ppf(1 - .05 / items, y + 1, 3000 - y) <= .07)
    pass_ = np.prod([binom.cdf(allowed(t[1]), 3000, .05) ** t[1] for t in stage])
    print(f"Criterion of stage A with 3000 samples: largest admissible count {allowed(4)} (4 items), {allowed(10)} (10 items) of 3000.")
    print(f"A test whose error rate is exactly .05 for each of the {sum(t[1] for t in stage)} items fails stage A with probability {1 - pass_:.2f}.\n")
    print("Error rates by item, mean and (standard error); recorded: decisions of the registered runs")
    with Pool() as pool:
        for d in DESIGNS:
            r = np.array([q for q in pool.map(one, [(d, s) for s in range(n)], chunksize=4) if q is not None])
            mean, se = r.mean(0), r.std(0, ddof=1) / len(r) ** .5
            print(*d[:4], f"({len(r)} data sets)")
            for name, q, e in zip(("limit", "variance", "known"), mean, se):
                pooled = r[:, ("limit", "variance", "known").index(name)].mean(1)
                print(f"  {name:9} {q.round(4)}  largest standard error {e.max():.4f}  all items {pooled.mean():.4f} ({pooled.std(ddof=1) / len(r) ** .5:.4f})")
            print(f"  mean ratio {mean[3].round(3)}\n  variance ratio, chain {mean[4].round(3)}, predicted {mean[5].round(3)}")
            print(f"  recorded: all items {archive[d]['rate']:.4f} ({archive[d]['se']:.4f}), largest {archive[d]['item_max']:.4f}", flush=True)
