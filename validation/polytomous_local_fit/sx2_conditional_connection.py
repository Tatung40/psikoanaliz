"""Complete enumeration of small sets of response tables with equal sufficient statistics (SX2_CONDITIONAL_TEST.md, section 12.5).

For all multisets of N response patterns of J items with K categories: in how many sets with more than one table do the moves of
the first two registrations (exchange; RSM: also turn) leave tables unconnected, and in how many when three persons may also move
round a hexagon of two items (link)? The move redraw connects every set by construction. RSM: every item shows every category.
Usage: python validation/polytomous_local_fit/sx2_conditional_connection.py
"""
from collections import defaultdict
from itertools import combinations, combinations_with_replacement, permutations, product
from multiprocessing import Pool

CASES = [("PCM", 3, 3, 3), ("PCM", 3, 3, 4), ("PCM", 3, 3, 5), ("PCM", 4, 3, 3), ("PCM", 3, 4, 3), ("PCM", 3, 4, 4), ("PCM", 5, 2, 4), ("PCM", 4, 2, 5),
         ("RSM", 3, 3, 3), ("RSM", 3, 3, 4), ("RSM", 3, 3, 5), ("RSM", 4, 3, 3), ("RSM", 3, 4, 4)]


def statistics(rows, model, K):
    count = [tuple(sum(r[j] == k for r in rows) for k in range(K)) for j in range(len(rows[0]))]
    scores = tuple(sorted(map(sum, rows)))
    return (scores, tuple(count)) if model == "PCM" else (scores, tuple(sum(k * n for k, n in enumerate(c)) for c in count), tuple(map(sum, zip(*count))))


def swapped(table, persons, columns):
    """The table after persons[i] took the response of persons[order[i]] in every item of columns {item: order}."""
    new = [list(table[p]) for p in persons]
    for j, order in columns.items():
        for i, other in enumerate(order):
            new[i][j] = table[persons[other]][j]
    if any(sum(n) != sum(table[p]) for n, p in zip(new, persons)):
        return None
    out = list(table)
    for n, p in zip(new, persons):
        out[p] = tuple(n)
    return tuple(sorted(out))


def neighbours(table, model, link):
    N, J = len(table), len(table[0])
    for pair in combinations(range(N), 2):
        for size in range(2, J):
            for items in combinations(range(J), size):
                yield swapped(table, pair, dict.fromkeys(items, (1, 0)))
        if model == "RSM":                                 # one person turns the pair of responses one way, the other one back
            for i, j in combinations(range(J), 2):
                a, b = (table[p] for p in pair)
                if a[i] - a[j] == b[j] - b[i] != 0:
                    out = list(table)
                    for p in pair:
                        row = list(table[p])
                        row[i], row[j] = row[j], row[i]
                        out[p] = tuple(row)
                    yield tuple(sorted(out))
    if link:
        for three in permutations(range(N), 3):
            for i, j in combinations(range(J), 2):
                yield swapped(table, three, {i: (1, 2, 0), j: (2, 0, 1)})


def case(design):
    model, J, K, N = design
    sets = defaultdict(list)
    for table in combinations_with_replacement(list(product(range(K), repeat=J)), N):
        if model == "PCM" or all(len({r[j] for r in table}) == K for j in range(J)):
            sets[statistics(table, model, K)].append(table)
    sets = [s for s in sets.values() if len(s) > 1]
    apart = []
    for link in (False, True):
        parts = []
        for tables in sets:
            inside, left, n = set(tables), set(tables), 0
            while left:
                stack, n = [left.pop()], n + 1
                while stack:
                    for other in neighbours(stack.pop(), model, link):
                        if other in left and other in inside:
                            left.discard(other)
                            stack.append(other)
            parts.append(n)
        apart.append((sum(n > 1 for n in parts), max(parts)))
    return design, len(sets), apart


if __name__ == "__main__":
    with Pool() as pool:
        for (model, J, K, N), sets, (old, new) in pool.imap(case, CASES):
            print(f"{model}, {J} items, {K} categories, {N} persons: {sets} sets with more than one table; unconnected with the old moves {old[0]} (at most {old[1]} parts), "
                  f"with hexagons {new[0]} (at most {new[1]} parts)", flush=True)
