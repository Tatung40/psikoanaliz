# SPDX-License-Identifier: GPL-3.0-or-later
"""Conditional test of S-X2 for the PCM and the RSM, valid for every sample size.

Written from the derivation in validation/polytomous_local_fit/SX2_CONDITIONAL_TEST.md; sources: Andersen (1973), Besag and
Clifford (1989), Diaconis and Sturmfels (1998), Ponocny (2001), Verhelst (2008).

In both models P(x) = exp(sum of the item parameters of the responses) * h(total score). The total scores of the persons and
    PCM: the category frequencies of every item,
    RSM: the item totals and the category frequencies of the whole table
are therefore sufficient. Given them
  1. all response tables are equally probable, whatever the parameters and the latent distribution are;
  2. the marginal maximum likelihood estimates, the expected frequencies and the pooled cells are constants, bit for bit
     (core.local_fit_models.score_rows).
So S-X2 can be compared with its values in random tables that share the sufficient statistics. The analysis is refused when an
item lacks a category; for the RSM the tables are therefore also restricted to those in which every item shows every category.

Validity. The tables come from a reversible Markov chain and the observed table gets a random place in it. The place and the
moves use random numbers that do not depend on the responses. Then p = share of the tables with a statistic at least as large as
the observed one has P(p <= a) <= a for every length and every mixing of the chain (Besag and Clifford, 1989, serial method).
Mixing decides about power and precision. The move `redraw` reaches every table of the set, so the chain is irreducible.

Scope. Every p tests one hypothesis: the model holds for the whole table. It does not say which item deviates, because one
deviating item changes the total scores and the estimates and with them the statistics of the other items. `without` tests the
model again for the test without item k, for every k. Every subset of items of a PCM or an RSM follows the same model, so the
hypothesis for the test without the only deviating item is true. `own` combines these p-values into one
valid p for every item.
"""
import secrets
from functools import lru_cache

import numpy as np
from scipy.special import gammaln

MODELS = ("PCM", "RSM")
ITEMS, CATEGORIES, PERSONS = (3, 60), (2, 7), (100, 20000)          # range of the validation (SX2_CONDITIONAL_TEST.md)
OWN_ITEMS, OWN_PERSONS = (4, 20), 5000    # range of the item statements; the time grows with the square of the test length
STEPS = 2                                  # moves between two tables of the chain
LINK, WIDE = .10, .05                      # shares of the moves `link` and `redraw`


def outside(x, categories, model):
    """Reason why no p-value is given for the complete responses x (persons x items), or None."""
    N, J = x.shape
    if not (ITEMS[0] <= J <= ITEMS[1] and CATEGORIES[0] <= min(categories) and max(categories) <= CATEGORIES[1] and PERSONS[0] <= N <= PERSONS[1]):
        return "S-X² p değeri yalnız 3–60 madde, 2–7 kategori ve 100–20 000 eksiksiz yanıtlı birey için doğrulandı; bu veri bu aralığın dışında."
    if model == "RSM" and any(len(np.unique(row)) < K for row, K in zip(x.T, categories)):
        return "S-X² p değeri verilmedi: eksiksiz yanıtlayan bireylerde bir maddenin bir kategorisi hiç gözlenmedi."
    return None


def outside_own(persons, items):
    """Reason why no p-value for single items is given, or None."""
    if OWN_ITEMS[0] <= items <= OWN_ITEMS[1] and persons <= OWN_PERSONS:
        return None
    return "Maddeye özgü p değeri 4–20 madde ve en çok 5000 birey için hesaplanır."


def length(items):
    """Tables of the chain with the observed one. Consecutive tables are more alike in short tests (SX2_CONDITIONAL_TEST.md, section 13)."""
    return 10000 if items < 10 else 4000


def new_seed():
    """Seed from the random source of the operating system. It must not be a function of the responses; it is stored with the
    result and repeats the analysis exactly. 15 digits at most, so that spreadsheets keep it."""
    return secrets.randbelow(10 ** 15)


@lru_cache(None)
def hexagons(one, two):
    """Changes of the frequencies of the response pairs (a, b) of two items that keep both margins and the frequencies of a + b.

    As polynomials in x^a y^b these changes are the multiples of (x - 1)(y - 1)(x - y). Listed: the ones with six cells,
    three gain (first row of a, first row of b) and three lose a person."""
    out = []
    for u in range(1, min(one, two)):
        for v in range(1, min(one, two) - u):
            for a in range(one - u - v):
                for b in range(two - u - v):
                    out.append(([[a + u + v, a, a + u], [a + u, a + u + v, a]], [[b + u, b + u + v, b], [b + u + v, b, b + u]]))
    return np.array(out).reshape(-1, 2, 2, 3)


class Tables:
    """Reversible chain on the response tables with the sufficient statistics of x (persons x items, codes 0..K-1, complete)."""

    def __init__(self, x, model, rng, categories=None):
        if model not in MODELS:
            raise ValueError("Geçersiz model.")
        self.x, self.shared, self.rng = np.array(x, np.int8).T.copy(), model == "RSM", rng
        self.J, self.N = self.x.shape
        self.K = int(self.x.max()) + 1
        self.categories = np.full(self.J, self.K) if categories is None else np.asarray(categories, int)
        self.logfactorial = gammaln(np.arange(self.N + 2) + 1.)
        if self.shared and not all(self._complete(row) for row in self.x):
            raise ValueError("Her maddede bütün kategoriler gözlenmelidir.")

    def _complete(self, row):
        return np.bincount(row, minlength=self.K).all()

    def _same(self, key):
        """Persons sorted by key, and the same with a random order inside every value of key."""
        return np.argsort(key.astype(np.int16), kind="stable"), np.argsort(key + self.rng.random(self.N))

    def exchange(self):
        """The items are split into two sets at random. Persons with equal sums over a set exchange their responses to it; one
        set does not affect the other, so both are renewed at once."""
        pick = self.rng.random(self.J) < .5
        for items in (np.flatnonzero(pick), np.flatnonzero(~pick)):
            if len(items) > 1:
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

    def link(self):
        """Two random items and one hexagon: the number of its steps is drawn from the exact conditional distribution, then the
        persons with the same sum a + b share the new pairs at random. This changes the joint frequencies of the two items,
        which `exchange` cannot do in a short or sparse table."""
        i, j = self.rng.choice(self.J, 2, replace=False)
        one, two = self.categories[i], self.categories[j]
        choice = hexagons(int(one), int(two))
        if not len(choice):
            return
        (gain, lose), (up, down) = choice[self.rng.integers(len(choice))]
        a, total = self.x[i], self.x[i] + self.x[j]
        count = np.bincount(a * two + self.x[j], minlength=one * two).reshape(one, two)
        plus, minus = count[gain, up], count[lose, down]
        steps = np.arange(-plus.min(), minus.min() + 1)
        if len(steps) == 1:
            return
        weight = -self.logfactorial[plus[:, None] + steps].sum(0) - self.logfactorial[minus[:, None] - steps].sum(0)
        weight = np.cumsum(np.exp(weight - weight.max()))
        step = steps[min(np.searchsorted(weight, self.rng.random() * weight[-1], "right"), len(steps) - 1)]
        count[gain, up] += step
        count[lose, down] -= step
        cells = np.lexsort((np.repeat(np.arange(one), two), np.add.outer(np.arange(one), np.arange(two)).ravel()))
        new = np.repeat(cells // two, count.ravel()[cells])                      # sorted by a + b
        self.x[i][np.argsort(total + self.rng.random(self.N))] = new
        self.x[j] = total - self.x[i]

    def redraw(self):
        """Blocks of m random persons draw new responses to a random set of items, uniformly among all responses with the same
        sums. A block keeps them when its own sufficient statistics stay. m = N with all items has a positive probability, so
        every table can follow every other one."""
        m, size = (min(1 + self.rng.geometric(.5), n) for n in (self.N, self.J))
        items, persons = self.rng.choice(self.J, size, replace=False), self.rng.permutation(self.N)[:self.N // m * m]
        old = self.x[np.ix_(items, persons)]
        left, new, ways = old.sum(0, dtype=np.int64), np.empty_like(old), [np.ones(1)]
        for i in items[:0:-1]:                                                   # numbers of responses of the last items by sum
            ways.append(np.convolve(ways[-1], np.ones(self.categories[i])))
        ways = ways[::-1]                                                        # ways[n]: of the items after the n-th
        for n, i in enumerate(items):
            rest = left[:, None] - np.arange(self.categories[i])
            table = np.where((rest >= 0) & (rest < len(ways[n])), ways[n][np.clip(rest, 0, len(ways[n]) - 1)], 0.).cumsum(1)
            new[n] = (self.rng.random(len(left))[:, None] * table[:, -1:] >= table).sum(1)
            left = left - new[n]
        a, b = (t.reshape(size, -1, m) for t in (old, new))
        if self.shared:
            keep = (a.sum(2, dtype=np.int64) == b.sum(2, dtype=np.int64)).all(0)
            a, b = (np.sort(t.transpose(1, 0, 2).reshape(-1, size * m), 1) for t in (a, b))
            keep &= (a == b).all(1)
        else:
            keep = (np.sort(a, 2) == np.sort(b, 2)).all((0, 2))
        at = np.repeat(keep, m)
        rows = self.x[items]
        rows[:, persons[at]] = new[:, at]
        if not self.shared or all(self._complete(row) for row in rows):
            self.x[items] = rows

    def move(self, steps):
        """Every step chooses one kind of move at random. All kinds are symmetric, so the chain is reversible and the uniform
        distribution on the set of tables stays."""
        for _ in range(steps):
            kind = self.rng.random()
            if kind < WIDE:
                self.redraw()
            elif kind < WIDE + LINK:
                self.link()
            elif self.shared and self.rng.random() < .5:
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
        self.free = np.array([max(sum(len(g) - 1 for g in pools[i]) - int(categories[i]) + 1, 1) for i in self.item], float)

    def __call__(self, x):
        """x: items x persons."""
        raw = np.bincount((self.base + x[self.item]).ravel(), minlength=len(self.cell_of))
        O = np.bincount(self.cell_of, raw, len(self.E) + 1)[1:]
        return np.add.reduceat((O - self.E) ** 2 / self.E, self.first)


def chain(x, model, categories, pools, seed, tables=None, steps=STEPS, stream=(0,)):
    """S-X2 in the tables of the chain (tables x items with cells), the place of the observed table and the Statistic.

    x: persons x items, complete. pools: cells of the observed calibration; they are the same for every table of the chain.
    seed: a whole number or a list of them, chosen without looking at the responses. stream: separates the chains of one seed."""
    x = np.asarray(x).astype(int)
    tables = tables or length(x.shape[1])
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=stream))
    statistic = Statistic(x.sum(1), categories, pools)
    values = np.empty((tables, len(statistic.item)))
    place = int(rng.integers(tables))
    values[place] = statistic(x.T)
    for path in (range(place + 1, tables), range(place - 1, -1, -1)):
        walk = Tables(x, model, rng, categories)
        for n in path:
            walk.move(steps)
            values[n] = statistic(walk.x)
    return values, place, statistic


def share(values, place):
    """Share of the tables with a value at least as large as the one at place, column by column. Equal tables give equal values
    up to rounding."""
    seen = values[place]
    return (values >= seen - 1e-9 * (1 + abs(seen))).mean(0)


def common(values, free):
    """One value per table for all items: the largest S-X2 on a common scale, the cube root scale of a chi-square variable with
    `free` degrees of freedom. The scale only balances the items: it depends on the cells, not on the table, and p does not rest
    on it. An item with the same value in every table says nothing and is left out."""
    moves = np.ptp(values, 0) > 1e-9 * (1 + values.max(0))
    if not moves.any():
        return np.zeros(len(values))
    part = 2 / (9 * free[moves])
    return ((np.cbrt(values[:, moves] / free[moves]) - 1 + part) / part ** .5).max(1)


def test(x, model, categories, pools, seed, tables=None, steps=STEPS, stream=(0,)):
    """p of S-X2 for every item (NaN without cells), one p for all items together, and the values in the chain.

    All of them test the model for the whole table. The common p uses the largest S-X2 of the items and needs no correction for
    their number."""
    values, place, statistic = chain(x, model, categories, pools, seed, tables, steps, stream)
    p = np.full(len(categories), np.nan)
    p[statistic.item] = share(values, place)
    return p, float(share(common(values, statistic.free), place)), values


def without(x, model, categories, seed, tables=1000):
    """The test repeated without item k, for every k: p of the items (row k, NaN for item k itself) and the common p. NaN when
    the shorter test gives no value. x: persons x items, complete."""
    from core import local_fit_models as models, local_fit_statistics as statistics
    x, categories = np.asarray(x, float), np.asarray(categories, int)
    each, every = np.full((len(categories),) * 2, np.nan), np.full(len(categories), np.nan)
    for k in range(len(categories)):
        use = np.delete(np.arange(len(categories)), k)
        try:
            fit = models.fit(x[:, use], model, categories[use])
            z, w = models.grid(fit["nodes"])
            pools = [r["groups"] for r in statistics.sx2(x[:, use], fit["curves"].probabilities(fit["v"], z), w, [0] * len(use))]
        except ValueError:
            continue
        if any(pools):
            each[k, use], every[k], _ = test(x[:, use], model, categories[use], pools, seed, tables, stream=(1, k))
    return each, every


def own(p, whole, each, every):
    """p of every item for "this item follows the model, and at most one other item does not", and p of "at most one item deviates".

    p, whole: item values and common value of `test`; each, every: result of `without`. If at most one item deviates, either the
    whole test or the test without this item follows the model, and there the p of every other item is valid. The largest p of
    an item over the whole test and the tests without another item is at least as large, so it is valid too. A missing value
    counts as 1."""
    full = lambda v: np.where(np.isfinite(v), v, 1.)
    return np.maximum(full(p), [np.delete(full(each[:, i]), i).max() for i in range(len(p))]), float(max(whole, full(every).max()))
