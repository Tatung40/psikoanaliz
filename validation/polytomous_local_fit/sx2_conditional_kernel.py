"""Exact transition probabilities of the moves of the conditional S-X2 test (SX2_CONDITIONAL_TEST.md, section 15).

The code of the application runs once for every possible sequence of its random decisions; the probabilities are added as
fractions. Nothing is simulated. For each set of tables with equal sufficient statistics: is every move symmetric, and can every
table follow every other one in a single `redraw`?
Usage: PYTHONPATH=. python validation/polytomous_local_fit/sx2_conditional_kernel.py [OUT.csv]
OUT.csv holds the positive probabilities for the comparison with base R (sx2_conditional_kernel.R).
"""
import sys
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from multiprocessing import Pool

import numpy as np

from core import local_fit_sx2_conditional as conditional

#        model, categories, rows, length of the window of `link` (None: as in the application)
CASES = dict(
    three=("PCM", (3, 3, 3), ((0, 0, 2), (1, 1, 1), (2, 2, 0)), None),
    four=("PCM", (3, 4, 3), ((0, 0, 1), (1, 1, 2), (2, 3, 0)), None),            # hexagons do not connect this set
    mixed=("PCM", (2, 3, 4), ((0, 1, 0), (1, 0, 3), (0, 2, 1)), None),
    square=("RSM", (3, 3, 3), ((0, 1, 2), (1, 2, 0), (2, 0, 1)), None),
    edge=("RSM", (3, 3, 3), ((0, 0, 1), (0, 0, 1), (1, 2, 0), (2, 1, 2)), None),  # neighbours in which an item lacks a category
    window=("PCM", (3, 3), ((2, 1), (0, 2), (1, 0)) * 2, 2),                     # three steps, window of two
)


@lru_cache(None)
def orders(n):
    return [np.array(p) for p in permutations(range(n))]


class Every(conditional.Draws):
    """Random decisions taken from a list; `chance` is the probability of the whole sequence."""

    def __init__(self):
        self.path = []

    def start(self):
        self.at, self.chance = 0, Fraction(1)

    def next(self):
        while self.path and self.path[-1][0] + 1 == self.path[-1][1]:
            self.path.pop()
        if self.path:
            self.path[-1][0] += 1
        return bool(self.path)

    def _one(self, chances):
        if self.at == len(self.path):
            self.path.append([0, len(chances)])
        n = self.path[self.at][0]
        self.at += 1
        self.chance *= chances[n]
        return n

    def below(self, n):
        return self._one([Fraction(1, n)] * n)

    def one_in(self, n):
        return self._one([Fraction(1, n), 1 - Fraction(1, n)]) == 0

    def coins(self, n):
        return np.array([self.below(2) for _ in range(n)]) == 1

    def permutation(self, n):
        return orders(n)[self.below(len(orders(n)))]

    def run(self, most):
        return 1 + self._one([Fraction(1, 2 ** n) for n in range(1, most)] + [Fraction(1, 2 ** (most - 1))])

    def weighted(self, weights):
        return self._one([Fraction(w, sum(weights)) for w in weights])

    def responses(self, K, rest, left):
        out = []
        for s in left:
            count = conditional.splits(K, rest)[0][s]
            use = [k for k in range(K) if count[k] > (count[k - 1] if k else 0)]
            out.append(use[self._one([Fraction(count[k] - (count[k - 1] if k else 0), count[-1]) for k in use])])
        return np.array(out)


def admissible(table, start, model, categories):
    count = lambda t: np.array([np.bincount(c, minlength=max(categories)) for c in t.T])
    a, b = count(table), count(start)
    if model == "PCM":
        return (a == b).all()
    return (table.sum(0) == start.sum(0)).all() and (a.sum(0) == b.sum(0)).all() and (a > 0).all()


def tables(model, categories, start):
    """All tables with the sufficient statistics of start, persons in the order of start."""
    rows = [[r for r in product(*map(range, categories)) if sum(r) == s] for s in start.sum(1)]
    return [t for t in map(np.array, product(*rows)) if admissible(t, start, model, categories)]


def row(job):
    """Probabilities of all tables after one move of the given kind from table i."""
    name, kind, i = job
    model, categories, start, window = CASES[name]
    if window:
        conditional.WINDOW = window
    everything = tables(model, categories, np.array(start))
    at = {t.astype(np.int8).tobytes(): n for n, t in enumerate(everything)}
    out, draws, more, runs = [Fraction(0)] * len(at), Every(), True, 0
    while more:
        draws.start()
        chain = conditional.Tables(everything[i], model, draws, categories)
        getattr(chain, kind)()
        out[at[chain.x.T.tobytes()]] += draws.chance
        runs, more = runs + 1, draws.next()
    return out, runs


def kinds(name):
    return ["exchange", "link"] + ["turn"] * (CASES[name][0] == "RSM") + ["redraw"] * (CASES[name][3] is None)


def shares(model):
    """Probabilities of the kinds of moves in `move`."""
    out, draws, more = {}, Every(), True
    while more:
        draws.start()
        chain = conditional.Tables(np.array(CASES["square"][2]), model, draws)
        for kind in ("exchange", "turn", "link", "redraw"):
            setattr(chain, kind, lambda kind=kind: out.__setitem__(kind, out.get(kind, 0) + draws.chance))
        chain.move(1)
        more = draws.next()
    return out


if __name__ == "__main__":
    archive, good = ["set,move,from,to,probability"], True
    print("shares of the moves:", *(f"{m} " + " ".join(f"{k} {v}" for k, v in sorted(shares(m).items())) for m in ("PCM", "RSM")), sep="\n  ")
    with Pool() as pool:
        for name, (model, categories, start, window) in CASES.items():
            names = ["|".join("".join(map(str, r)) for r in t.tolist()) for t in tables(model, categories, np.array(start))]
            n = len(names)
            for kind in kinds(name):
                r = pool.map(row, [(name, kind, i) for i in range(n)], chunksize=1)
                p = [q for q, _ in r]
                archive += [f"{name},{kind},{names[i]},{names[j]},{v}" for i, q in enumerate(p) for j, v in enumerate(q) if v]
                symmetric = all(p[i][j] == p[j][i] for i in range(n) for j in range(i))
                total, reach = all(sum(q) == 1 for q in p), np.linalg.matrix_power(np.array([[float(v > 0) for v in q] for q in p]) + np.eye(n), n) > 0
                parts = len({tuple(q) for q in reach})
                least = min(map(min, p))
                good &= symmetric and total and (kind != "redraw" or least > 0)
                print(f"{name} ({model}, categories {categories}, {len(start)} persons, {n} tables) {kind}: {sum(k for _, k in r)} sequences, rows sum to 1 {total}, "
                      f"symmetric {symmetric}, {parts} connected part{'s' * (parts > 1)}, smallest probability {least}", flush=True)
    print("every move is exactly symmetric and redraw connects every set" if good else "FAILED")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            f.write("\n".join(archive) + "\n")
    raise SystemExit(not good)
