"""Rejection rates of S-X2 for data from the fitted PCM or RSM, with the engine of the application.

Every sample runs the complete procedure: responses, calibration, pooling, S-X2, reference distribution. Compared references:
  limit : weighted chi-square of core.local_fit_sx2_reference
  m = q : chi-square with cells - score groups - q degrees of freedom, for q = 1, K - 1, K and K + 1
Usage, from the repository root:
  PYTHONPATH=. python validation/polytomous_local_fit/sx2_simulation.py STAGE OUTPUT.json [SAMPLES]
  PYTHONPATH=. python validation/polytomous_local_fit/sx2_simulation.py check A.json B.json C.json D.json misfit.json
The stages, seeds and criteria are fixed in SX2_NULL_DISTRIBUTION.md, section 8.
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import beta, chi2

from core import local_fit_models as models
from core import local_fit_statistics as statistics
from core.local_fit_sx2_reference import Reference, tail

ALPHA = (.01, .05, .10)


def truth(model, items, k, shape, sd):
    """Fixed parameters of a design. shape: centred, spread (locations from -2.5 to 2.5) or skewed (all items 1.5 above the mean)."""
    K = np.full(items, k) if k else np.resize([2, 3, 4, 5], items)
    location = np.linspace(-1, 1, items) * (2.5 if shape == "spread" else 1.) + (1.5 if shape == "skewed" else 0.)
    location = location[np.argsort(np.arange(items) * 7 % max(items, 8), kind="stable")]
    curves, d = models.Curves(model, K), []
    for j, n in enumerate(K):
        step = np.linspace(-1, 1, n - 1) * .5 * (n - 2)
        if model == "PCM":                                 # unequal distances, different for every item
            step = step + .35 * np.sin(1.7 * j + 2.3 * np.arange(n - 1))
        d.append(-np.cumsum(location[j] + step - step.mean()))
    if model == "PCM":
        return curves, np.r_[np.log(sd), np.concatenate(d)]
    c = np.array([v[-1] for v in d]) / (k - 1)
    return curves, np.r_[np.log(sd), c, d[0][:-1] - np.arange(1, k - 1) * c[0]]


def sample(task):
    design, seed, number = task
    model, items, k, persons, shape, sd, gap = design[:7]
    g = np.random.default_rng([seed, number, items, k, persons, int(10 * sd), int(100 * gap), len(shape), int(model == "RSM")])
    curves, v = truth(*design[:3], shape, sd)
    z = g.normal(size=persons)
    P = curves.probabilities(v, z)
    if len(design) > 7:                                    # item 4 (index 3) has slope 2, same intercepts
        q = P[3] * np.exp(np.exp(v[0]) * z[:, None] * np.arange(k))
        P[3] = q / q.sum(1, keepdims=True)
    x = np.column_stack([(g.random(persons)[:, None] > p.cumsum(1)[:, :-1]).sum(1) for p in P]).astype(float)
    if gap:
        x[g.random(x.shape) < gap] = np.nan
    whole = np.isfinite(x).all(1)
    out = np.full((items, 5), np.nan)                      # S-X2, cells - groups, mean of the limit, p, smallest expected
    if any(len(np.unique(x[whole, j])) < curves.K[j] for j in range(items)):
        return out
    try:
        fit = models.fit(x, model, curves.K)
        z, w = models.grid(fit["nodes"])
        rows = statistics.sx2(x[whole], fit["curves"].probabilities(fit["v"], z), w, np.zeros(items))
        reference = Reference(fit, np.bincount(x[whole].sum(1).astype(int), minlength=int(curves.K.sum()) - items + 1),
                              x[~whole & np.isfinite(x).any(1)])
    except ValueError:
        return out
    for i, r in enumerate(rows):
        if r["groups"] is None or not np.isfinite(r["stat"]):
            continue
        try:
            a = reference.weights(i, r["groups"])
            out[i] = r["stat"], r["df"], a.sum(), tail(r["stat"], a), min(c[1] for q in r["groups"] for c in q)
        except statistics.Unavailable:
            out[i, :2] = r["stat"], r["df"]
    return out


def summary(design, results):
    stat, free, mean, p, low = np.moveaxis(results, 2, 0)
    R, J = p.shape
    k = truth(*design[:3], *design[4:6])[0].K
    done = np.isfinite(stat).any(1)
    bad = ~np.isfinite(p)
    table = dict(design=list(design), samples=R, not_calibrated=int((~done).sum()), not_evaluable=float(bad[done].mean()) if done.any() else 1.,
                 used=float(np.nanmean((free - mean)[done])), used_items=np.nanmean((free - mean)[done], 0).round(3).tolist(),
                 bias=float(np.nanmean((stat - mean)[done])), bias_se=float(np.nanstd(np.nanmean((stat - mean)[done], 1), ddof=1) / done.sum() ** .5))
    candidates = dict(limit=p)
    for name, m in (("m = 1", np.ones(J)), ("m = K - 1", k - 1), ("m = K", k), ("m = K + 1", k + 1)):
        with np.errstate(invalid="ignore"):
            candidates[name] = np.where(free - m > 0, chi2.sf(stat, free - m), np.nan)
    for name, q in candidates.items():
        q, row = q[done], {}
        for alpha in ALPHA:
            hit, seen = np.where(np.isfinite(q), q < alpha, np.nan), np.isfinite(q)
            each = np.nanmean(hit, 1)
            n, y = seen.sum(0), np.nansum(hit, 0)
            upper = beta.ppf(1 - .05 / J, y + 1, np.maximum(n - y, 1e-9))
            row[str(alpha)] = dict(rate=float(np.nanmean(hit)), se=float(np.nanstd(each, ddof=1) / np.isfinite(each).sum() ** .5),
                                   item_min=float(np.nanmin(np.nanmean(hit, 0))), item_max=float(np.nanmax(np.nanmean(hit, 0))), item_upper=float(upper.max()))
        table[name] = row
    return table


def designs(stage):
    """(model, items, categories or 0 for 2 to 5, persons, shape, latent sd, share of missing responses)"""
    both = ("RSM", "PCM")
    if stage == "development":
        return [(m, j, k, n, "centred", 1., 0.) for m in both for j, k, n in ((4, 4, 1000), (10, 4, 1000), (20, 5, 500), (20, 5, 2000))]
    if stage == "A":
        return [(m, j, k, n, "centred", 1., 0.) for m in both for j, k in ((4, 3), (4, 5), (10, 3)) for n in (300, 1000, 5000)]
    if stage == "B":
        return [(m, j, k, n, "centred", 1., 0.) for m in both for j, k in ((10, 5), (20, 3)) for n in (300, 1000, 5000)] + \
               [(m, 20, 5, n, "centred", 1., 0.) for m in both for n in (500, 2000)]
    if stage == "C":
        return [(m, 8, 4, n, shape, sd, gap) for m in both for n, shape, sd, gap in
                ((1000, "spread", 1., 0.), (1000, "skewed", 1., 0.), (1000, "centred", .5, 0.), (1000, "centred", 2., 0.),
                 (1000, "centred", 1., .05), (300, "skewed", 1., 0.))] + [("PCM", 8, 0, n, "centred", 1., 0.) for n in (300, 1000, 5000)]
    if stage == "D":
        return [(m, 40, 3, 1000, "centred", 1., 0.) for m in both]
    if stage == "misfit":
        return [(m, 10, 4, 1000, "centred", 1., 0., "misfit") for m in both]
    raise ValueError(stage)


def check(paths):
    """Applies the criteria of the protocol to the recorded results. Prints every violation."""
    failures = 0
    for path in paths:
        with open(path, encoding="utf-8") as file:
            tables = json.load(file)
        stage, found = path.rsplit("/", 1)[-1].split(".")[0], []
        for t in tables:
            r, name = t["limit"]["0.05"], " ".join(map(str, t["design"]))
            low, high = r["rate"] - 1.96 * r["se"], r["rate"] + 1.96 * r["se"]
            if stage == "misfit":
                hits, n = t["changed_item"]["limit"], t["samples"] - t["not_calibrated"]
                bound = beta.ppf(.025, hits, n - hits + 1) if hits else 0.
                print(f"{name}: changed item rejected in {hits} of {n} samples, lower limit {bound:.3f}")
                found += [f"{name}: misfit not detected"] * (not bound > .10)
                continue
            if stage == "A":
                found += [f"{name}: upper limit of an item {r['item_upper']:.4f}"] * (r["item_upper"] > .07)
                found += [f"{name}: standard error {r['se']:.4f}"] * (r["se"] > .004)
            found += [f"{name}: lower limit {low:.4f}"] * (low < .03)
            found += [f"{name}: interval {low:.4f} to {high:.4f} outside .04 to .06"] * (low > .06 or high < .04)
            found += [f"{name}: {t['not_evaluable']:.4f} without a result"] * (t["not_evaluable"] > .01)
        if stage != "misfit":
            rate = np.mean([t["limit"]["0.05"]["rate"] for t in tables])
            se = np.sum([t["limit"]["0.05"]["se"] ** 2 for t in tables]) ** .5 / len(tables)
            print(f"stage {stage}: {len(tables)} designs, mean rate {rate:.4f}, 95% interval {rate - 1.96 * se:.4f} to {rate + 1.96 * se:.4f}")
            found += [f"stage {stage}: mean rate outside .04 to .06"] * (not (rate - 1.96 * se >= .04 and rate + 1.96 * se <= .06))
        failures += len(found)
        print("\n".join("FAILED " + f for f in found) or f"stage {stage}: all criteria hold")
    return failures


if __name__ == "__main__":
    if sys.argv[1] == "check":
        sys.exit(check(sys.argv[2:]) > 0)
    stage, path = sys.argv[1:3]
    seed, samples = dict(development=(20261230, 300), A=(20270101, 3000), B=(20270102, 1000), C=(20270103, 1500), D=(20270104, 400), misfit=(20270105, 300))[stage]
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else samples
    out = []
    with Pool() as pool:
        for design in designs(stage):
            start = time.time()
            r = np.array(pool.map(sample, [(design, seed, n) for n in range(samples)], chunksize=2))
            t = summary(design, r)
            if stage == "misfit":
                t["changed_item"] = {n: int(np.sum(q < .05)) for n, q in (("limit", r[:, 3, 3]), ("m = K", chi2.sf(r[:, 3, 0], r[:, 3, 1] - design[2])))}
            out.append(t)
            print(*design, f"used {t['used']:.2f} bias {t['bias']:+.2f} ({t['bias_se']:.2f}) out {t['not_calibrated']} {t['not_evaluable']:.3f} |",
                  "  ".join(f"{n} {t[n]['0.05']['rate']:.3f}" for n in ("limit", "m = 1", "m = K - 1", "m = K", "m = K + 1")),
                  f"({t['limit']['0.05']['se']:.3f}) items {t['limit']['0.05']['item_min']:.3f}-{t['limit']['0.05']['item_max']:.3f}  .01: {t['limit']['0.01']['rate']:.3f}  {time.time() - start:.0f} s", flush=True)
            with open(path, "w", encoding="utf-8") as file:
                json.dump(out, file, indent=1)
