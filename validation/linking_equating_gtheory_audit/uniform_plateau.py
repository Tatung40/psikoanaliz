"""Random counts with gaps for uniform_plateau.R: python uniform_plateau.py OUT.json"""
import json
import sys

import numpy as np

from core import equating_kernel as K

rng, cases = np.random.default_rng(20261229), []
while len(cases) < 1500:
    n, kind = int(rng.integers(5, 26)), len(cases) % 3
    f, g = (rng.multinomial(int(rng.integers(20, 400)), rng.dirichlet(np.ones(n))) * (rng.random(n) > rng.choice([0, .3, .6])) for _ in "XY")
    if kind == 1:
        g = f.copy()                       # identical forms
    if kind == 2:                          # unequal forms that share the level 1/2 across a gap
        f, g = f.copy(), g.copy(); f[n // 2] = g[n // 2] = 0
        f[0] = g[0] = f[-1] = g[-1] = 1
        for v in (f, g):
            v[0] += max(0, v[n // 2:].sum() - v[:n // 2].sum()); v[-1] += max(0, v[:n // 2].sum() - v[n // 2:].sum())
    if min(np.count_nonzero(f), np.count_nonzero(g)) < 2 or min(f[0], f[-1]) == 0:
        continue                           # scores outside the observed range are refused by the earlier rule
    try:
        o = K.kernel_equate("EG", kernel="uniform", r=f / f.sum(), s=g / g.sum(), N=int(f.sum()), M=int(g.sum()))
        out = dict(y=[f"{v:.17g}" for v in o["eqYx"]], hx=o["h"]["hx"], hy=o["h"]["hy"])
    except ValueError as error:
        assert "sabit kal" in str(error), error
        out = dict(y=[], hx=None, hy=None)
    cases.append(dict(f=f.tolist(), g=g.tolist(), **out))
json.dump(cases, open(sys.argv[1], "w"))
