"""Synthetic response data for the R comparison. Usage: PYTHONPATH=. python fixtures.py OUTPUT_DIRECTORY"""
import json
import sys
from pathlib import Path

import numpy as np

MODELS = ("GRM", "PCM", "GPCM", "RSM", "NRM")
# name: persons, category counts (RSM: the largest count for every item), slope range, location shift, share missing, dependence
DESIGNS = {
    "mixed": (1000, (2, 3, 4, 5, 4, 3, 5, 4), (.8, 2.), 0., 0., 0.),
    "short": (400, (3, 3, 4, 3), (.8, 1.6), 0., 0., 0.),
    "skewed": (250, (4, 5, 4, 4, 5, 3), (.8, 1.8), 1.6, 0., 0.),
    "missing": (800, (3, 4, 4, 3, 5, 4, 2), (.8, 1.8), 0., .15, 0.),
    "dependent": (900, (3, 4, 4, 4, 3, 4), (.9, 1.5), 0., 0., 1.5),
    "extreme": (700, (3, 4, 3, 2, 4, 3), (2.5, 4.), .5, 0., 0.),
}
LONG = {"long": (2000, (5, 4, 3, 5, 2) * 6, (.6, 2.), 0., 0., 0.)}


def responses(model, design, seed):
    """Responses from the model itself; dependence adds a common factor to the first two items."""
    n, K, slopes, shift, missing, dependence = design
    rng = np.random.default_rng(seed)
    if model == "RSM":
        K = (max(K),) * len(K)
    steps = np.sort(rng.normal(0, .8, max(K) - 1))
    while True:
        theta, nuisance, x = rng.normal(size=n), rng.normal(size=n), np.empty((n, len(K)))
        for j, k in enumerate(K):
            a = rng.uniform(*slopes) if model in ("GRM", "GPCM") else 1.
            t = theta + (dependence * nuisance if j < 2 else 0.)
            if model == "GRM":
                b = np.sort(rng.normal(shift, 1., k - 1)) + np.arange(k - 1) * .2
                x[:, j] = (rng.logistic(size=n)[:, None] < a * (t[:, None] - b)).sum(1)
                continue
            if model == "NRM":
                eta = np.outer(t, np.r_[0., rng.normal(.6, 1., k - 1)]) + np.r_[0., rng.normal(-shift / 2, .6, k - 1)]
            else:
                b = steps + rng.normal(shift, .5) if model == "RSM" else np.sort(rng.normal(shift, .9, k - 1))
                eta = np.arange(k) * a * t[:, None] - a * np.r_[0., np.cumsum(b)]
            p = np.exp(eta - eta.max(1, keepdims=True))
            x[:, j] = (rng.random(n)[:, None] > (p / p.sum(1, keepdims=True)).cumsum(1)[:, :-1]).sum(1)
        if missing:
            x[rng.random(x.shape) < missing] = np.nan
        if all(len(np.unique(c[np.isfinite(c)])) == k for c, k in zip(x.T, K)):
            return x


def cases():
    for m, model in enumerate(MODELS):
        for d, (name, design) in enumerate((DESIGNS | (LONG if model in ("GRM", "GPCM") else {})).items()):
            yield f"{model}_{name}", model, responses(model, design, 1000 * m + d + 1)


def main(target):
    from core import local_fit_models as models
    from core import local_fit_polytomous as L
    target.mkdir(parents=True, exist_ok=True)
    for name, model, x in cases():
        y, names, labels = L.prepare(np.asarray(x), model)
        fit = models.fit(y, model, [len(v) for v in labels])
        s, d = fit["curves"].lines(fit["v"])
        wle = L.expected_scores(fit, y, "WLE")[0]
        sd = float(np.exp(fit["v"][0])) if model in ("PCM", "RSM") else 1.
        (target / f"{name}.json").write_text(json.dumps(dict(
            name=name, model=model, K=[len(v) for v in labels], nodes=fit["nodes"], sd=sd, slope=list(s), intercept=list(d),
            rsm=[float(v) for v in fit["v"]] if model == "RSM" else None, wle=[None if np.isnan(t) else float(t) for t in wle],
            loglik=fit["loglik"], data=[[None if np.isnan(v) else int(v) for v in row] for row in y])))
        print(name, fit["loglik"], fit["nodes"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
