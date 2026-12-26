# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit linearization conditional on fixed raters and observed category support.

Adapted from the owner-supplied derivation following Gwet (2014).
No interval coverage claim. No ordinal-alpha or random-rater extension.
"""
import numpy as np
from scipy.stats import t

METHODS = ("fleiss_kappa", "scott_pi", "conger_kappa", "gwet_ac1", "gwet_ac2",
           "brennan_prediger", "percent_agreement", "kripp_nominal", "kripp_interval", "kripp_ratio")


def for_data(method, data):
    from core import rater_reliability as rr
    if method not in METHODS or not rr.applicable(method, data)[0]:
        return None
    cats = data.categories()
    q = len(cats)
    if q < 2:
        return None
    counts = rr._counts(data, cats)
    size = counts.sum(axis=1)
    alpha = method.startswith("kripp_")
    if alpha:
        counts = counts[size >= 2]
        size = counts.sum(axis=1)
    n = len(size)
    if n < 2 or min(size) < 2:
        return None
    share = counts / size[:, None]
    pi = counts.sum(axis=0)/size.sum() if alpha else share.mean(axis=0)
    weighted, expected = counts, pi
    if method in ("gwet_ac2", "kripp_interval", "kripp_ratio"):
        if method == "kripp_ratio":
            x = np.asarray(cats, float)
            w = 1 - ((x[:, None]-x)/(x[:, None]+x))**2
        else:
            w = rr._quadratic_weights(cats)
        weighted, expected = counts @ w.T, w @ pi
    matched = (counts*(weighted-1)).sum(axis=1)
    observed = matched / (size*(size-1))
    # Chance agreement is quadratic. Its differential contributes twice
    # the centred single-factor replacement, also for distinct rater pairs.
    if alpha:
        observed = matched / (size.mean()*(size-1))
        base = observed.mean()
        pa = base + (1-base)/size.sum()
        pe = pi @ expected
        change = size/size.mean()-1
        obs_delta = observed-base-base*change
        exp_delta = counts @ expected / size.mean()-pe*(1+change)
    else:
        pa = base = observed.mean()
        obs_delta = observed-pa
        if method in ("brennan_prediger", "percent_agreement"):
            pe = 1/q if method=="brennan_prediger" else 0.
            exp_delta = 0.
        else:
            if method.startswith("gwet_"):
                factor = 1/(q-1) if method=="gwet_ac1" else w.sum()/(q*(q-1))
                chance = factor*(share @ (1-pi))
            elif method == "conger_kappa":
                index = {v:j for j,v in enumerate(cats)}
                x = np.array([[index[v] for v in row] for row in rr._wide(data)])
                k = x.shape[1]
                marginal = np.array([np.bincount(col, minlength=q)/n for col in x.T])
                others = marginal.sum(axis=0) - marginal
                chance = others[np.arange(k), x].sum(axis=1)/(k*(k-1))
            else:
                chance = share @ pi
            pe = chance.mean()
            exp_delta = chance - pe
    if not np.isfinite(pe) or 1-pe <= 1e-12:
        return None
    estimate = float((pa-pe)/(1-pe))
    influence = (obs_delta - 2*(1-base)/(1-pe)*exp_delta)/(1-pe)
    se = float(np.linalg.norm(influence)/np.sqrt(n*(n-1)))
    if not np.isfinite([estimate, se]).all() or se <= 0 or np.ptp(influence) == 0:
        return None
    # irrCAC 1.4 uses original n for the t quantile even when alpha omits
    # unpairable rows from the linearization. Only the upper limit is capped.
    half = float(t.ppf(.975, data.n_units-1))*se
    return dict(estimate=estimate, se=se, ci95=[estimate-half, min(1., estimate+half)])
