"""Chain of the application against the exact values of base R (sections 13 and 16 of SX2_CONDITIONAL_TEST.md).

The values of base R are read from EVIDENCE_sx2_conditional_fitted.txt, the output of sx2_conditional_fitted.R.
Usage: PYTHONPATH=. python validation/polytomous_local_fit/sx2_conditional_fitted_compare.py
"""
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from core import local_fit_models as models
from core.local_fit_statistics import sx2
from core.local_fit_sx2_conditional import test

DATA = dict(first="000 010 012 100 100 101 112 121 122 122 201 210 222", second="000 000 010 020 110 111 111 201 202 211 212 212 221")
CHAINS, TABLES, SEED, LIMIT = 12, 20000, 20301006, 3.5


def chain(job):
    name, model, number = job
    x = np.array([list(map(int, r)) for r in DATA[name].split()], float)
    fit = models.fit(x, model, [3] * 3)
    z, w = models.grid(fit["nodes"])
    rows = sx2(x, fit["curves"].probabilities(fit["v"], z), w, [0] * 3)
    p, common, _ = test(x, model, [3] * 3, [r["groups"] for r in rows], [SEED, len(name), len(model + name), model == "PCM", number], TABLES)
    return [r["stat"] for r in rows], [sum(map(len, r["groups"])) for r in rows], np.r_[p, common]


if __name__ == "__main__":
    lines = (Path(__file__).parent / "EVIDENCE_sx2_conditional_fitted.txt").read_text().splitlines()
    good = True
    with Pool() as pool:
        for line in lines[:4]:
            name, model = line.split(":")[0].split()
            number = lambda text, n: np.array([float(v) for v in re.search(text + r"((?: [\d.]+){" + str(n) + "})", line)[1].split()])
            stat, cells = number("S-X2", 3), number("cells", 3)
            exact = np.r_[number("exact p", 3), number("common", 1)]
            runs = pool.map(chain, [(name, model, k) for k in range(CHAINS)])
            p = np.array([r[2] for r in runs])
            error = p.std(0, ddof=1) / CHAINS ** .5
            off = np.where(error > 0, abs(p.mean(0) - exact) / np.where(error > 0, error, 1), 0)
            holds = abs(np.array(runs[0][0]) - stat).max() < 1e-4 and runs[0][1] == cells.tolist() and (abs(p.mean(0) - exact) <= LIMIT * error + 1e-6).all()
            good &= bool(holds)
            print(f"{name} {model}: S-X2 differs by at most {abs(np.array(runs[0][0]) - stat).max():.0e}, cells {'equal' if runs[0][1] == cells.tolist() else 'DIFFERENT'}; "
                  f"mean p {p.mean(0).round(5)}, exact {exact}, difference / standard error at most {off.max():.2f} ({'holds' if holds else 'FAILS'}: limit {LIMIT})", flush=True)
    raise SystemExit(not good)
