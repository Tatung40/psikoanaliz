"""50-digit check of the category probabilities, the pair tables and the S-X2 expectations by complete enumeration.

Every response pattern of a short test is enumerated at every node, so nothing is shared with the recursion or the formulas of
the application. Usage: PYTHONPATH=. python multiprecision.py
"""
from decimal import Decimal as D, getcontext
from itertools import product
from math import prod

import numpy as np

from core import local_fit_models as models
from core import local_fit_statistics as S

getcontext().prec = 50
# model: free parameters of a four-item test, including steep slopes and thresholds far from the centre
CASES = {
    "GRM": ((3, 4, 2, 3), [6., 1.2, -.4, 4., 9., np.log(18.), 3., np.log(1e-3), np.log(2.), -1., -14., np.log(3.)]),
    "GPCM": ((3, 4, 2, 3), [6., 1.2, -.4, 4., 12., -9., 3., -2., 5., -1., -14., 6.]),
    "PCM": ((3, 4, 2, 3), [1.1, 12., -9., 3., -2., 5., -1., -14., 6.]),
    "RSM": ((4, 4, 4, 4), [.7, 5., -4., 0., 1., 2., -3.]),
    "NRM": ((3, 4, 2, 3), [5., -3., 1., -2., .5, 2., -4., 4., 9., -8., 0., 2., 3., -1., 6., -6.]),
}


def exact(model, K, v, z):
    """Category probabilities at one node from the definitions in core.local_fit_models."""
    v, z, J = [D(float(t)) for t in v], D(float(z)), len(K)
    out, at, F = [], 0, sum(K) - J
    for j, k in enumerate(K):
        own = range(at, at + k - 1)
        at += k - 1
        if model == "GRM":
            d = [v[J + own[0]]]
            for i in own[1:]:
                d.append(d[-1] - v[J + i].exp())
            above = [D(1)] + [1 / (1 + (-(v[j] * z + t)).exp()) for t in d] + [D(0)]
            out.append([a - b for a, b in zip(above, above[1:])])
            continue
        if model == "GPCM":
            eta = [c * v[j] * z + v[J + i] for c, i in enumerate(own, 1)]
        elif model == "PCM":
            eta = [c * v[0].exp() * z + v[1 + i] for c, i in enumerate(own, 1)]
        elif model == "RSM":
            T = [D(0)] + v[J + 1:] + [D(0)]
            eta = [c * v[0].exp() * z + c * v[1 + j] + T[c] for c in range(1, k)]
        else:
            eta = [v[i] * z + v[F + i] for i in own]
        up = [D(1)] + [e.exp() for e in eta]
        out.append([u / sum(up) for u in up])
    return out


def check(model, nodes=61):
    """Largest relative differences: probabilities, pair tables, conditional S-X2 proportions."""
    K, v = CASES[model]
    z, w = models.grid(nodes)
    curves = models.Curves(model, K)
    P = curves.probabilities(np.array(v), z)
    weight = [(-D(float(t)) ** 2 / 2).exp() for t in z]
    weight = [t / sum(weight) for t in weight]
    Q = [exact(model, K, v, t) for t in z]
    far = lambda a, b: float(abs(D(float(a)) - b) / b) if b > D("1e-290") else 0.
    probability = max(far(P[j][q, k], Q[q][j][k]) for q in range(nodes) for j in range(len(K)) for k in range(K[j]))
    pair = 0.
    for i in range(len(K)):
        for j in range(i + 1, len(K)):
            mine = P[i].T @ (w[:, None] * P[j])
            for a, b in product(range(K[i]), range(K[j])):
                pair = max(pair, far(mine[a, b], sum(weight[q] * Q[q][i][a] * Q[q][j][b] for q in range(nodes))))
    top = sum(K) - len(K)
    joint = [[[D(0)] * k for k in K] for _ in range(top + 1)]
    total = [D(0)] * (top + 1)
    for pattern in product(*map(range, K)):
        p = sum(weight[q] * prod(Q[q][j][k] for j, k in enumerate(pattern)) for q in range(nodes))
        total[sum(pattern)] += p
        for j, k in enumerate(pattern):
            joint[sum(pattern)][j][k] += p
    L, rest = S.score_distributions(P)
    conditional = 0.
    for j in range(len(K)):
        mine = S.expected_by_score(P, w, j, L, rest)
        for s in range(top + 1):
            for k in range(K[j]):
                target = joint[s][j][k] / total[s]
                conditional = max(conditional, far(mine[s, k], target) if target > 0 else abs(mine[s, k]))
    return dict(probability=probability, pair=pair, conditional=conditional)


if __name__ == "__main__":
    for name in CASES:
        print(name, {k: f"{v:.2g}" for k, v in check(name).items()})
