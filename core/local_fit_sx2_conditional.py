# SPDX-License-Identifier: GPL-3.0-or-later
"""Conditional test of S-X2 for the PCM and the RSM, exact for every sample size.

Written from the derivation in validation/polytomous_local_fit/SX2_CONDITIONAL_TEST.md; sources: Andersen (1973), Besag and
Clifford (1989), Diaconis and Sturmfels (1998), Ponocny (2001), Verhelst (2008).

In both models P(x) = exp(sum of the item parameters of the responses) * h(total score). The total scores of the persons and
    PCM: the category frequencies of every item,
    RSM: the item totals and the category frequencies of the whole table
are therefore sufficient. Given them
  1. all response tables are equally probable, whatever the parameters and the latent distribution are;
  2. the marginal maximum likelihood estimates, the expected frequencies and the pooled cells are constants.
So S-X2 can be compared with its values in random tables that share the sufficient statistics. No estimate, no large-sample
approximation and no minimum expected frequency enters the error rate. The analysis is refused when an item lacks a category;
for the RSM the tables are therefore also restricted to those in which every item shows every category.

The tables come from a reversible Markov chain. The observed table gets a random place in the chain, which makes
p = (number of tables with S-X2 at least as large, the observed one included) / (number of tables)
a valid p-value for every length and every mixing of the chain (Besag and Clifford, 1989, serial method).
"""
from zlib import crc32

import numpy as np

MODELS = ("PCM", "RSM")
ITEMS, CATEGORIES, PERSONS = (3, 60), (2, 7), (100, 20000)          # range of the validation (SX2_CONDITIONAL_TEST.md)
STEPS = 2                                  # moves between two tables of the chain




def outside(x, categories, model):
    """Reason why no p-value is given for the complete responses x (persons x items), or None."""
    N, J = x.shape
    if not (ITEMS[0] <= J <= ITEMS[1] and CATEGORIES[0] <= min(categories) and max(categories) <= CATEGORIES[1] and PERSONS[0] <= N <= PERSONS[1]):
        return "S-X² p değeri yalnız 3–60 madde, 2–7 kategori ve 100–20 000 eksiksiz yanıtlı birey için doğrulandı; bu veri bu aralığın dışında."
    if model == "RSM" and any(len(np.unique(row)) < K for row, K in zip(x.T, categories)):
        return "S-X² p değeri verilmedi: eksiksiz yanıtlayan bireylerde bir maddenin bir kategorisi hiç gözlenmedi."
    return None


def length(items):
    """Tables of the chain with the observed one. Consecutive tables are more alike in short tests (SX2_CONDITIONAL_TEST.md, section 9)."""
    return 8000 if items < 10 else 4000


class Tables:
    """Reversible chain on the response tables with the sufficient statistics of x (persons x items, codes 0..K-1, complete)."""

    def __init__(self, x, model, rng):
        if model not in MODELS:
            raise ValueError("Geçersiz model.")
        self.x, self.shared, self.rng = np.array(x, np.int8).T.copy(), model == "RSM", rng
        self.J, self.N = self.x.shape
        self.K = int(self.x.max()) + 1
        if self.shared and not all(self._complete(row) for row in self.x):
            raise ValueError("Her maddede bütün kategoriler gözlenmelidir.")

    def _complete(self, row):
        return np.bincount(row, minlength=self.K).all()

    def _same(self, key):
        """Persons sorted by key, and the same with a random order inside every value of key."""
        return np.argsort(key.astype(np.int16), kind="stable"), np.argsort(key + self.rng.random(self.N))

    def exchange(self):
        """Persons with equal sums over a random set of items exchange their responses to these items."""
        while True:
            items = np.flatnonzero(self.rng.random(self.J) < .5)
            if len(items) > 1:
                break
        part = self.x[items]
        here, there = self._same(part.sum(0, dtype=np.int16))
        part[:, here] = part[:, there]
        self.x[items] = part

    def turn(self):
        """RSM only. In random pairs of items, persons with equal |difference| exchange the sign of the difference: some persons
        swap their two responses. Item totals, total scores and the category frequencies of the table stay."""
        order = self.rng.permutation(self.J)
        for i, j in zip(order[:self.J // 2], order[self.J // 2:]):
            a, b = self.x[i], self.x[j]
            d = a - b
            here, there = self._same(abs(d))
            swap = np.zeros(self.N, bool)
            swap[here] = (d[here] > 0) != (d[there] > 0)
            one, two = np.where(swap, b, a), np.where(swap, a, b)
            if self._complete(one) and self._complete(two):
                self.x[i], self.x[j] = one, two

    def move(self, steps):
        for _ in range(steps):
            if self.shared and self.rng.random() < .5:
                self.turn()
            else:
                self.exchange()


class Statistic:
    """S-X2 of all items at fixed cells and expected frequencies. pools: per item the result of local_fit_statistics.pool, or None."""

    def __init__(self, score, categories, pools):
        size, start, E, first = int(np.sum(categories)) - len(categories) + 1, 0, [], []
        self.item = [i for i, g in enumerate(pools) if g is not None]
        cell_of, base = [], []
        for i in self.item:
            K = int(categories[i])
            table = np.full((size, K), -1)
            first.append(len(E))
            for g in pools[i]:
                for _, e, members in g:
                    for s, k in members:
                        table[s, k] = len(E)
                    E.append(e)
            cell_of.append(table.ravel())
            base.append(start + score * K)
            start += size * K
        self.cell_of, self.base = np.concatenate(cell_of) + 1, np.array(base)
        self.E, self.first = np.array(E), np.array(first)

    def __call__(self, x):
        """x: items x persons."""
        raw = np.bincount((self.base + x[self.item]).ravel(), minlength=len(self.cell_of))
        O = np.bincount(self.cell_of, raw, len(self.E) + 1)[1:]
        return np.add.reduceat((O - self.E) ** 2 / self.E, self.first)


def test(x, model, categories, pools, seed, tables=None, steps=STEPS):
    """p-values of S-X2 (NaN for items without cells) and the values in the chain, tables x items with cells.

    x: persons x items, complete. pools: cells of the observed calibration; they are the same for every table of the chain.
    The random numbers depend on seed and data: a fixed seed must not give the observed table the same place in every study."""
    x = np.asarray(x).astype(int)
    tables = tables or length(x.shape[1])
    rng = np.random.default_rng([seed, crc32(x.astype(np.int8).tobytes())])
    statistic = Statistic(x.sum(1), categories, pools)
    values = np.empty((tables, len(statistic.item)))
    place = int(rng.integers(tables))
    observed = values[place] = statistic(x.T)
    for path in (range(place + 1, tables), range(place - 1, -1, -1)):
        chain = Tables(x, model, rng)
        for n in path:
            chain.move(steps)
            values[n] = statistic(chain.x)
    p = np.full(len(categories), np.nan)
    p[statistic.item] = (values >= observed - 1e-9 * (1 + observed)).mean(0)      # equal tables give equal values up to rounding
    return p, values
