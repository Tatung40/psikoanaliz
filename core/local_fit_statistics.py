# SPDX-License-Identifier: GPL-3.0-or-later
# The order of the pooling steps in pool() is adapted from the R package "mirt", version 1.48 (R/utils.R, collapseCells), by
# Phil Chalmers <rphilip.chalmers@gmail.com> (aut, cre) and contributors, distributed under "GPL (>= 3)". Source:
# https://cran.r-project.org/package=mirt. Everything else in this file is written from the cited articles.
"""Local dependence and item fit statistics for unidimensional models with two or more categories per item.

Every function takes category probabilities P_i(k | z) on a grid, so one implementation serves all models. The caller
supplies the probabilities; nothing here estimates or changes a parameter.

Local dependence (pairs of items)
  Q3 (Yen, 1984): correlation of d_i = x_i - E(X_i | theta) and d_j over the persons who answered both items.
      It needs ordered categories, because d_i uses the category scores. Adjusted Q3 = Q3 - mean Q3
      (Christensen, Makransky & Horton, 2017).
  LD-X2, LD-G2 (Chen & Thissen, 1997): Pearson and likelihood ratio statistics of the observed two-way table against
      N_ij * sum_q w_q P_i(k | z_q) P_j(m | z_q). Reference: chi-square with (K_i - 1)(K_j - 1) degrees of freedom. The
      parameters come from all items, so that distribution is an approximation, also in large samples.
      Effect size: V = sqrt(X2 / (N_ij * min(K_i - 1, K_j - 1))). For ordered categories it carries the sign of the
      difference between the observed and expected Goodman-Kruskal gamma. Relabelling the categories leaves
      X2, G2 and V unchanged, so they also hold for nominal categories.

Item fit
  S-X2 (Orlando & Thissen, 2000; Kang & Chen, 2008, 2011, for ordered categories): observed and expected categories
      within groups of persons with the same total score s,
          E_i(k | s) = N_s * sum_q w_q P_i(k | z_q) L_-i(s - k | z_q) / sum_q w_q L(s | z_q),
      where L is the total score distribution (Lord & Wingersky, 1984) and L_-i leaves item i out.
      Degrees of freedom = cells - score groups - parameters of the item response function. This published rule is an
      approximation. The application does not use it for the PCM and the RSM (core.local_fit_sx2_reference).
      It needs complete responses and ordered categories: with nominal categories the total score depends on arbitrary codes.
  Pooling of sparse cells follows the published behaviour of R mirt 1.48 and 1.49 (Chalmers, 2012), step by step, so
      results can be compared with that package. Every cell stays a union of (score, category) cells of the same item.
"""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2

MIN_EXPECTED = 1.                          # smallest expected frequency of a pooled S-X2 cell
MIN_PAIRS = 30                             # persons who answered both items; same rule as core.irt_q3


class Unavailable(ValueError):
    """The statistic is not defined for this item, pair or data set."""


# ------------------------------------------------------------------ local dependence
def q3_matrix(x, expected, min_pairs=MIN_PAIRS):
    """Q3 and the number of common responses. x, expected: persons x items; NaN marks a missing response or score."""
    d = np.asarray(x, float) - np.asarray(expected, float)
    seen = np.isfinite(d)
    J = d.shape[1]
    q, n = np.full((J, J), np.nan), np.zeros((J, J), int)
    for i in range(J):
        for j in range(i + 1, J):
            both = seen[:, i] & seen[:, j]
            n[i, j] = n[j, i] = both.sum()
            if both.sum() < min_pairs:
                continue
            u, v = d[both, i], d[both, j]
            u, v = u - u.mean(), v - v.mean()
            su, sv = np.sqrt(u @ u), np.sqrt(v @ v)
            if min(su, sv) <= 1e-12 * np.sqrt(both.sum()):      # a residual without variance has no correlation
                continue
            q[i, j] = q[j, i] = np.clip(u @ v / (su * sv), -1., 1.)
    return q, n


def adjusted(q):
    """Q3 minus the mean of all defined pairs, and that mean."""
    pairs = q[np.triu_indices(len(q), 1)]
    mean = float(np.mean(pairs[np.isfinite(pairs)])) if np.isfinite(pairs).any() else np.nan
    return q - mean, mean


def _gamma(table):
    """Goodman-Kruskal gamma of a table with ordered rows and columns."""
    below = table[::-1].cumsum(0)[::-1]
    below = np.vstack([below[1:], np.zeros((1, table.shape[1]))])
    left = np.hstack([np.zeros((len(table), 1)), below.cumsum(1)[:, :-1]])
    right = below.sum(1, keepdims=True) - below.cumsum(1)
    concordant, discordant = (table * right).sum(), (table * left).sum()
    total = concordant + discordant
    return (concordant - discordant) / total if total > 0 else np.nan


def pair_table(x, P, w, i, j):
    """Observed and model-implied two-way table of items i and j over the persons who answered both."""
    both = np.isfinite(x[:, i]) & np.isfinite(x[:, j])
    Ki, Kj = P[i].shape[1], P[j].shape[1]
    observed = np.bincount(x[both, i].astype(int) * Kj + x[both, j].astype(int), minlength=Ki * Kj).reshape(Ki, Kj)
    return observed.astype(float), both.sum() * (P[i].T @ (w[:, None] * P[j]))


def local_dependence(x, P, w, ordered=True, min_pairs=MIN_PAIRS):
    """One record per item pair: X2, G2, df, both p-values, V, N and the smallest expected frequency."""
    out = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            O, E = pair_table(x, P, w, i, j)
            n, df = int(O.sum()), (O.shape[0] - 1) * (O.shape[1] - 1)
            row = dict(i=i, j=j, n=n, df=df, X2=np.nan, G2=np.nan, p_X2=np.nan, p_G2=np.nan, V=np.nan,
                       min_expected=float(E.min()) if n else np.nan, low=float(np.mean(E < 5)) if n else np.nan)
            if n >= min_pairs and E.min() > 0:
                X2 = float(((O - E) ** 2 / E).sum())
                some = O > 0                                     # sum of O - E is zero; subtracting it avoids cancellation
                G2 = float(2 * ((O[some] * np.log(O[some] / E[some])).sum() - (O - E).sum()))
                V = np.sqrt(X2 / (n * min(O.shape[0] - 1, O.shape[1] - 1)))
                if ordered:
                    change = _gamma(O) - _gamma(E)
                    V = np.nan if np.isnan(change) else -V if change < 0 else V
                row.update(X2=X2, G2=G2, V=float(V), p_X2=float(chi2.sf(X2, df)), p_G2=float(chi2.sf(max(G2, 0.), df)))
            out.append(row)
    return out


# ------------------------------------------------------------------ total score distribution
def _add_item(L, p):
    """Total score distribution after one more item. L: scores x nodes; p: nodes x categories."""
    out = np.zeros((len(L) + p.shape[1] - 1, L.shape[1]))
    for k in range(p.shape[1]):
        out[k:k + len(L)] += L * p[:, k]
    return out


def score_distributions(P):
    """L(s | z) of all items and, for each item, of all other items. Sums of nonnegative terms only."""
    J, one = len(P), np.ones((1, len(P[0])))
    rest = [None] * J

    def split(items, L):
        if len(items) == 1:
            rest[items[0]] = L
            return
        half = len(items) // 2
        for keep, add in ((items[:half], items[half:]), (items[half:], items[:half])):
            M = L
            for i in add:
                M = _add_item(M, P[i])
            split(keep, M)

    split(list(range(J)), one)
    return _add_item(rest[0], P[0]), rest


def expected_by_score(P, w, i, total, rest):
    """E_i(k | s) as proportions, scores 0..S x categories; total and rest come from score_distributions."""
    marginal = total @ w
    if not (marginal > 1e-290).all():
        raise Unavailable("Toplam puan dağılımı sayısal olarak hesaplanamadı.")
    K = P[i].shape[1]
    out = np.zeros((len(total), K))
    for k in range(K):
        out[k:k + len(rest[i]), k] = rest[i] @ (w * P[i][:, k])
    return out / marginal[:, None]


# ------------------------------------------------------------------ pooling of sparse cells
def pool(O, E, first, last, minimum=MIN_EXPECTED):
    """Pool the (score, category) cells of one item.

    O, E: scores x categories. first, last: lowest and highest score at which every category is possible.
    Returns a list of score groups; each group is a list of cells [observed, expected, members], where members is the set
    of (score, category) cells in it.

    The order of the steps is the one of R mirt 1.48 and 1.49:
      1. scores below first (above last) join first (last): some of their categories are impossible;
      2. scores without persons are dropped, and a score with one person joins the next score (the last joins the previous one);
      3. within a score, the category with the smallest expected frequency joins its smaller neighbour until all reach the
         minimum or two are left. R mirt marks the scores that need this before the one-person scores of step 2 are removed and
         does not shift the marks afterwards. This choice of cells is kept: it changes which neighbours are joined, not the
         validity of the partition;
      4. a last or rare category column joins the column before it;
      5. scores that still have a cell below the minimum join the neighbouring score with fewer persons.
    """
    K = O.shape[1]
    if first > last:
        raise Unavailable("Test bu madde için çok kısa: her kategorinin mümkün olduğu bir toplam puan yok.")
    groups = {}
    for s in range(1, len(O) - 1):
        groups.setdefault(min(max(s, first), last), []).append(s)
    rows = [[[sum(O[s, k] for s in g), sum(E[s, k] for s in g), frozenset((s, k) for s in g)] for k in range(K)]
            for _, g in sorted(groups.items())]
    join = lambda a, b: [a[0] + b[0], a[1] + b[1], a[2] | b[2]]
    size = lambda row: sum(c[0] for c in row)
    empty = [0., 0., frozenset()]

    rows = [r for r in rows if size(r) > 0]
    marked = [any(c[1] < minimum for c in r) for r in rows]
    if len(rows) < 2:
        raise Unavailable("Yeterli sayıda dolu puan grubu yok.")
    single = []
    for n in range(len(rows) - 1):
        if size(rows[n]) == 1:
            rows[n + 1] = [join(a, b) for a, b in zip(rows[n + 1], rows[n])]
            single.append(n)
    rows = [r for n, r in enumerate(rows) if n not in single]
    if len(rows) > 1 and size(rows[-1]) == 1:
        rows[-2] = [join(a, b) for a, b in zip(rows[-2], rows[-1])]
        rows.pop()
    if len(rows) < 2:
        raise Unavailable("Yeterli sayıda dolu puan grubu yok.")

    for n, row in enumerate(rows):
        if K > 2 and marked[n]:
            row = list(row)
            while len(row) > 2:
                values = [c[1] for c in row]
                at = max(m for m, v in enumerate(values) if v == min(values))
                near = [m for m in (at - 1, at + 1) if 0 <= m < len(row)]
                to = min(near, key=lambda m: values[m])
                row[to] = join(row[to], row[at])
                del row[at]
                if all(c[1] >= minimum for c in row):
                    break
            rows[n] = row + [empty] * (K - len(row))

    width = K
    while width > 2 and sum(r[width - 1][1] for r in rows) < minimum * np.ceil(len(rows) * .1):
        rows = [r[:width - 2] + [join(r[width - 2], r[width - 1])] for r in rows]
        width -= 1
    dropped = []
    for m in range(width - 1, 0, -1):
        if np.mean([r[m][1] > 0 for r in rows]) < .05:
            rows = [r[:m - 1] + [join(r[m - 1], r[m])] + r[m:] for r in rows]
            dropped.append(m)
    rows = [[c for m, c in enumerate(r) if m not in dropped] for r in rows]
    if len(rows[0]) < 2:
        raise Unavailable("Beklenen sıklıklar tek kategoride toplanıyor.")

    low = lambda r: any(0 < c[1] < minimum for c in r)
    while len(rows) > 1 and any(map(low, rows)):
        at = next(n for n, r in enumerate(rows) if low(r))
        near = [n for n in (at - 1, at + 1) if 0 <= n < len(rows)]
        to = min(near, key=lambda n: size(rows[n]))
        rows[to] = [join(a, b) for a, b in zip(rows[to], rows[at])]
        del rows[at]
    if len(rows) < 2:
        raise Unavailable("Beklenen sıklıklar tek puan grubunda toplanıyor.")
    return [[c for c in r if c[1] > 0] for r in rows]


def sx2(x, P, w, parameters, minimum=MIN_EXPECTED):
    """S-X2 of every item for complete responses x (persons x items, codes 0..K-1).

    parameters: number of estimated parameters in each item response function. Returns records with stat, df, p, rmsea, reason,
    the pooled groups and the observed and expected tables before pooling.
    """
    x = np.asarray(x)
    if not np.isfinite(x).all():
        raise Unavailable("S-X² eksiksiz yanıt gerektirir.")
    x = x.astype(int)
    N, score = len(x), x.sum(1)
    total, rest = score_distributions(P)
    out = []
    for i, p in enumerate(P):
        K, S = p.shape[1], len(total) - 1
        O = np.zeros((S + 1, K))
        np.add.at(O, (score, x[:, i]), 1.)
        E = expected_by_score(P, w, i, total, rest) * O.sum(1, keepdims=True)
        row = dict(stat=np.nan, df=np.nan, p=np.nan, rmsea=np.nan, reason=None, groups=None, observed=O, expected=E)
        try:
            if (O.sum(0) == 0).any():
                raise Unavailable("Bir kategoride yanıt yok.")
            groups = pool(O, E, K - 1, S - K + 1, minimum)
            df = sum(map(len, groups)) - len(groups) - int(parameters[i])
            row["groups"] = groups
            if df <= 0:
                raise Unavailable("Serbestlik derecesi kalmadı.")
            stat = float(sum((o - e) ** 2 / e for g in groups for o, e, _ in g))
            row.update(stat=stat, df=df, p=float(chi2.sf(stat, df)), rmsea=float(np.sqrt(max(stat - df, 0.) / (df * (N - 1)))))
        except Unavailable as reason:
            row["reason"] = str(reason)
        out.append(row)
    return out


# ------------------------------------------------------------------ persons
def eap(x, P, z, w):
    """Posterior mean on the grid; NaN without any response."""
    loglik = np.zeros((len(x), len(z)))
    for i, p in enumerate(P):
        seen = np.isfinite(x[:, i])
        with np.errstate(divide="ignore"):
            loglik[seen] += np.log(p).T[x[seen, i].astype(int)]
    with np.errstate(divide="ignore"):
        loglik += np.log(w)
    post = np.exp(loglik - logsumexp(loglik, axis=1, keepdims=True))
    out = post @ z
    out[~np.isfinite(x).any(1)] = np.nan
    return out


def wle(x, curves, low=-12., high=12., points=481):
    """Warm (1989) weighted likelihood estimate: root of score + J / (2 I), I = sum P'^2 / P, J = sum P' P'' / P.

    curves(z) returns per item P, P' / P and P'' / P (nodes x categories). The equation is scanned on a grid; a person with
    more than one root, or without a root between low and high, gets NaN.
    """
    def equation(theta, y, own):
        """own: one theta for each person; otherwise every person at every theta."""
        score = info = skew = 0.
        for i, (p, r, q) in enumerate(curves(theta)):
            seen = np.isfinite(y[:, i])
            code = np.where(seen, y[:, i], 0).astype(int)
            a, b = (p * r * r).sum(1), (p * r * q).sum(1)
            if own:
                score = score + seen * r[np.arange(len(theta)), code]
                info, skew = info + seen * a, skew + seen * b
            else:
                score = score + seen[:, None] * r.T[code]
                info, skew = info + np.outer(seen, a), skew + np.outer(seen, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            return score + skew / (2 * info)

    grid = np.linspace(low, high, points)
    out = np.full(len(x), np.nan)
    rows = np.flatnonzero(np.isfinite(x).any(1))
    for part in np.array_split(rows, len(rows) // 2000 + 1):
        sign = np.sign(equation(grid, x[part], False))
        change = (sign[:, :-1] != sign[:, 1:]) & (sign[:, :-1] != 0)
        good = np.flatnonzero((change.sum(1) == 1) & np.isfinite(sign).all(1))
        at = change[good].argmax(1)
        a, b, up = grid[at], grid[at + 1], sign[good, at]
        for _ in range(60):
            mid = (a + b) / 2
            same = np.sign(equation(mid, x[part[good]], True)) == up
            a, b = np.where(same, mid, a), np.where(same, b, mid)
        out[part[good]] = (a + b) / 2
    return out
