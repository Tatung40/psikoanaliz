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
Mixing decides about precision and may cost power; no power is guaranteed.

Random numbers. In the model of independent fair random bits every decision has exactly the stated probability: `Draws` uses
whole numbers only, no rounded probabilities and no sorting by random fractions. Every move is then exactly symmetric, and
`redraw` proposes a new table for all persons and items with a fixed positive probability, so every table can follow every other
one. The program replaces the bits by a generator with a finite state (PCG64), started from a seed below 10^15. The statements
hold for the program as far as its output cannot be told apart from random bits.

Scope. p of `test` tests one hypothesis: the model holds for the whole table. It does not say which item deviates, because one
deviating item changes the total scores and the estimates and with them the statistics of the other items. `without` tests the
model again for the test without item k, for every k; `own` combines these p-values. Hypothesis of `own` for item i: item i and
all other items except at most one follow the model together. Every value is valid by itself; it is not corrected for the number
of items, and a large value is no evidence that the item fits.
"""
import secrets
from functools import lru_cache
from math import prod

import numpy as np

MODELS = ("PCM", "RSM")
NOT_FINITE = "S-X² p değeri verilmedi: istatistik ya da beklenen sıklıklar sonlu değil."
ITEMS, CATEGORIES, PERSONS = (3, 60), (2, 7), (100, 20000)          # range of the validation (SX2_CONDITIONAL_TEST.md)
OWN_ITEMS, OWN_PERSONS = (4, 20), 5000    # range of the item statements; the time grows with the square of the test length
STEPS = 2                                  # moves between two tables of the chain
KINDS = 20                                 # of 20 moves on average 1 is `redraw`, 2 are `link`, the others `exchange` or `turn`
FULL = 64                                  # one of 64 `redraw` moves proposes new responses for the whole table
WINDOW = 128                               # largest number of steps `link` chooses from
BITS = 62                                  # random bits per response in `redraw`; more are drawn when they do not decide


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


@lru_cache(4096)
def ways(categories):
    """Numbers of response patterns by their sum, for items with these numbers of categories (whole numbers of any size)."""
    if not categories:
        return (1,)
    before, K = ways(categories[:-1]), categories[-1]
    return tuple(sum(before[max(0, s - K + 1):s + 1]) for s in range(len(before) + K - 1))


@lru_cache(1024)
def splits(K, rest):
    """For an item with K categories, followed by items with the categories `rest`: among all patterns with the sum `left`, the
    numbers with response <= 0, 1, ..., K - 1 (rows: left), and the first K - 1 of them as shares of the last one, in whole
    units of 2^-BITS, rounded down."""
    after = ways(rest)
    count = []
    for left in range(len(after) + K - 1):
        row, total = [], 0
        for k in range(K):
            total += after[left - k] if 0 <= left - k < len(after) else 0
            row.append(total)
        count.append(row)
    return count, np.array([[(c << BITS) // row[-1] for c in row[:-1]] for row in count], np.int64)


def line(plus, minus, low, high):
    """Weights of the steps low..high of a hexagon: 1 / product of the factorials of the six cell frequencies, times a common
    factor that makes all of them whole numbers. plus, minus: frequencies of the gaining and the losing cells at step 0."""
    up = [prod(int(c) - t for c in minus) for t in range(low, high)]
    down = [prod(int(c) + t + 1 for c in plus) for t in range(low, high)]
    before, after = [1], [1]
    for u, d in zip(up, reversed(down)):
        before.append(before[-1] * u)
        after.append(after[-1] * d)
    return [a * b for a, b in zip(before, reversed(after))]


class Draws:
    """Random decisions of the chain. Given independent fair random bits every outcome has exactly the stated probability. Whole
    numbers below n come from rejection: a draw outside the range is repeated, never folded or rounded."""

    def __init__(self, seed, stream=()):
        self.rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=stream))

    def below(self, n):
        """0, ..., n - 1 with equal probability; n may have any size."""
        if n <= 1 << 62:
            return int(self.rng.integers(n))
        size = (n - 1).bit_length()
        while True:
            value = int.from_bytes(self.rng.bytes((size + 7) // 8), "little") >> -size % 8
            if value < n:
                return value

    def one_in(self, n):
        return self.below(n) == 0

    def coins(self, n):
        return self.rng.integers(0, 2, n, dtype=np.int8) == 1

    def permutation(self, n):
        """All n! orders with equal probability (exchanges with whole numbers from rejection)."""
        return self.rng.permutation(n)

    def run(self, most):
        """Number of tosses of a coin up to the first tail, at most `most`: P(n) = 2^-n for n < most."""
        n = 1
        while n < most and self.below(2):
            n += 1
        return n

    def weighted(self, weights):
        """Place in a list of whole numbers, with probability proportional to them."""
        at, n = self.below(sum(weights)), 0
        while at >= weights[n]:
            at -= weights[n]
            n += 1
        return n

    def responses(self, K, rest, left):
        """For every person the response to an item with K categories in a pattern drawn uniformly among all patterns of this item
        and the items `rest` with the sum `left`. The response is the number of shares count[k] / count[-1], k < K - 1, that a
        uniform number U does not lie below. The first BITS bits of U decide unless they equal those of a share."""
        count, share = splits(K, rest)
        first, bound = self.rng.integers(0, 1 << BITS, len(left)), share[left]
        new = (first[:, None] >= bound).sum(1)
        for n in np.flatnonzero((first[:, None] == bound).any(1)):
            new[n] = self._decide(int(first[n]), BITS, count[left[n]])
        return new

    def _decide(self, first, bits, count):
        while True:
            low = [c << bits for c in count[:-1]]                                # U lies in [first, first + 1) / 2^bits
            above, below = [first * count[-1] >= c for c in low], [(first + 1) * count[-1] <= c for c in low]
            if all(a or b for a, b in zip(above, below)):
                return sum(above)
            first, bits = first << 62 | self.below(1 << 62), bits + 62


class Tables:
    """Reversible chain on the response tables with the sufficient statistics of x (persons x items, codes 0..K-1, complete).

    Every move chooses its persons, items and kinds without looking at the responses, or as a function of quantities that the
    move keeps. Each choice then leads from table a to table b exactly as often as from b to a."""

    def __init__(self, x, model, draws, categories=None):
        if model not in MODELS:
            raise ValueError("Geçersiz model.")
        self.x, self.shared, self.draws = np.array(x, np.int8).T.copy(), model == "RSM", draws
        self.J, self.N = self.x.shape
        self.K = int(self.x.max()) + 1
        self.categories = [self.K] * self.J if categories is None else [int(k) for k in categories]
        if self.shared and not all(self._complete(row) for row in self.x):
            raise ValueError("Her maddede bütün kategoriler gözlenmelidir.")

    def _complete(self, row):
        return np.bincount(row, minlength=self.K).all()

    def _same(self, key):
        """Persons grouped by the whole number key, and the same groups with a uniformly random order inside each."""
        order = self.draws.permutation(self.N)
        return np.argsort(key, kind="stable"), order[np.argsort(key[order], kind="stable")]

    def exchange(self):
        """The items are split into two sets at random. Persons with equal sums over a set exchange their responses to it; one
        set does not affect the other, so both are renewed at once."""
        pick = self.draws.coins(self.J)
        for items in (np.flatnonzero(pick), np.flatnonzero(~pick)):
            if len(items) > 1:
                part = self.x[items]
                here, there = self._same(part.sum(0, dtype=np.int16))
                part[:, here] = part[:, there]
                self.x[items] = part

    def turn(self):
        """RSM only. In random pairs of items, persons with equal |difference| exchange the sign of the difference: some persons
        swap their two responses. Item totals, total scores and the category frequencies of the table stay. A pair of items keeps
        its responses when one of them would lose a category."""
        order = self.draws.permutation(self.J)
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
        which `exchange` cannot do in a short or sparse table. When more than WINDOW steps are possible, the choice is made in a
        window of that length whose place around the present step is uniform."""
        i, j = self.draws.permutation(self.J)[:2]
        one, two = self.categories[i], self.categories[j]
        choice = hexagons(one, two)
        if not len(choice):
            return
        (gain, lose), (up, down) = choice[self.draws.below(len(choice))]
        a, total = self.x[i], self.x[i] + self.x[j]
        count = np.bincount(a * two + self.x[j], minlength=one * two).reshape(one, two)
        plus, minus = count[gain, up], count[lose, down]
        low, high = -int(plus.min()), int(minus.min())
        if low == high:
            return
        if high - low >= WINDOW:
            start = -self.draws.below(WINDOW)
            low, high = max(low, start), min(high, start + WINDOW - 1)
        step = low + self.draws.weighted(line(plus, minus, low, high))
        count[gain, up] += step
        count[lose, down] -= step
        cells = np.lexsort((np.repeat(np.arange(one), two), np.add.outer(np.arange(one), np.arange(two)).ravel()))
        self.x[i][self._same(total)[1]] = np.repeat(cells // two, count.ravel()[cells])            # both sorted by a + b
        self.x[j] = total - self.x[i]

    def redraw(self):
        """Blocks of m random persons draw new responses to a random set of items, uniformly among all patterns with the same
        sums. A block keeps them when its own sufficient statistics stay. One in FULL of these moves takes all persons as one
        block and all items. It proposes every table with the same total scores with the same positive probability, so every
        table of the set can follow every other one, for every number of persons."""
        if self.draws.one_in(FULL):
            m, size = self.N, self.J
        else:
            m, size = 1 + self.draws.run(self.N - 1), 1 + self.draws.run(self.J - 1)
        items, persons = self.draws.permutation(self.J)[:size], self.draws.permutation(self.N)[:self.N // m * m]
        old = self.x[np.ix_(items, persons)]
        left, new = old.sum(0, dtype=np.int64), np.empty_like(old)
        for n, i in enumerate(items):
            new[n] = self.draws.responses(self.categories[i], tuple(sorted(self.categories[k] for k in items[n + 1:])), left)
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
        """Every step chooses one kind of move with fixed probabilities. All kinds are symmetric, so the chain is reversible and
        the uniform distribution on the set of tables stays."""
        for _ in range(steps):
            kind = self.draws.below(KINDS)
            if kind == 0:
                self.redraw()
            elif kind < 3:
                self.link()
            elif self.shared and self.draws.below(2):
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
        if not (np.isfinite(self.E).all() and (self.E > 0).all()):
            raise ValueError(NOT_FINITE)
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
    draws = Draws(seed, stream)
    statistic = Statistic(x.sum(1), categories, pools)
    values = np.empty((tables, len(statistic.item)))
    place = draws.below(tables)
    values[place] = statistic(x.T)
    for path in (range(place + 1, tables), range(place - 1, -1, -1)):
        walk = Tables(x, model, draws, categories)
        for n in path:
            walk.move(steps)
            values[n] = statistic(walk.x)
    return values, place, statistic


def share(values, place):
    """Share of the tables with a value at least as large as the one at place, column by column. Equal tables give equal values
    up to rounding. A comparison with a value that is not finite is always false and would make p too small: refused."""
    if not np.isfinite(values).all():
        raise ValueError(NOT_FINITE)
    seen = values[place]
    return (values >= seen - 1e-9 * (1 + abs(seen))).mean(0)


def common(values, free):
    """One value per table for all items: the largest S-X2 on a common scale, the cube root scale of a chi-square variable with
    `free` degrees of freedom. The scale only balances the items: it depends on the cells, not on the table, and p does not rest
    on it. An item with the same value in every table says nothing and is left out."""
    if not np.isfinite(values).all():
        raise ValueError(NOT_FINITE)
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
            if any(pools):
                each[k, use], every[k], _ = test(x[:, use], model, categories[use], pools, seed, tables, stream=(1, k))
        except ValueError:
            continue
    return each, every


def own(p, whole, each, every):
    """p*_i of every item and p of "at most one item deviates".

    p, whole: item values and common value of `test`; each, every: result of `without`.
    Hypothesis of p*_i: there is an item k (or none) other than i such that the model holds for the test without k. If no item
    has to be left out, p_i of the whole test is valid; otherwise p_i of the test without k is. The largest of these p-values is
    at least as large as the valid one, so P(p*_i <= a) <= a. This holds for every item by itself. For a statement about several
    items at once the values have to be corrected for their number. A missing value counts as 1."""
    full = lambda v: np.where(np.isfinite(v), v, 1.)
    return np.maximum(full(p), [np.delete(full(each[:, i]), i).max() for i in range(len(p))]), float(max(full(whole), full(every).max()))
