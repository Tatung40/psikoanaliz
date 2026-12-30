"""Development for the second registration of SX2_CONDITIONAL_TEST.md: precision of p for different numbers of moves between two tables.

For p = .5, the worst case, the standard deviation of p follows from the autocorrelation of "S-X2 not below its median" in one chain of
24000 moves. Compared at an equal number of 8000 moves, hence at nearly equal cost. The error rate is not looked at.
Usage: PYTHONPATH=.:validation/polytomous_local_fit python validation/polytomous_local_fit/sx2_conditional_spacing.py
"""
from multiprocessing import Pool

import numpy as np

import sx2_conditional_practical as practical
from core.local_fit_sx2_conditional import test

DEVELOPMENT = [("RSM", 4, 5, 1000, "centred", 1.), ("PCM", 3, 4, 500, "centred", 1.), ("RSM", 10, 3, 1000, "centred", 1.),
               ("PCM", 5, 0, 800, "centred", 1.), ("RSM", 3, 3, 600, "centred", 1.), ("PCM", 4, 3, 1000, "spread", 1.),
               ("RSM", 8, 4, 800, "centred", 1.), ("PCM", 8, 3, 800, "centred", 1.)]


def run(design):
    values = test(*practical.data(*design), 99, 24000, 1)[1]
    above = (values >= np.median(values, 0)).astype(float)
    above -= above.mean(0)
    out = []
    for steps in (1, 2, 3, 4):
        h = above[::steps]
        factor = 1 + 2 * sum((h[k:] * h[:-k]).mean(0) for k in range(1, 40 // steps + 1)) / (h ** 2).mean(0)
        out.append((factor * .25 / (8000 / steps)) ** .5)
    return np.max(out, 1)


if __name__ == "__main__":
    print("standard deviation of p at p = .5, 8000 moves, largest over the items; 8000 tables with 1 move, 4000 with 2, 2667 with 3, 2000 with 4")
    with Pool() as pool:
        for design, sd in zip(DEVELOPMENT, pool.imap(run, DEVELOPMENT)):
            print(*design[:4], "|", *(f"{v:.4f}" for v in sd), flush=True)
