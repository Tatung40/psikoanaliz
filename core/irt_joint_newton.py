"""Safeguarded joint Newton ascent for smooth marginal ML/MAP objectives.

Uses the exact score and exact observed information supplied by the caller. The likelihood, prior, box and tolerance
are the caller's and never change. The result is a stationary point, not an inferential statement.
"""
import numpy as np


class NotSolved(ValueError):
    """code: BOUNDARY (no interior solution reached) or STALL (computational failure)."""
    def __init__(self, code, index=()):
        super().__init__(code)
        self.code, self.index = code, tuple(int(i) for i in index)


def ascend(evaluate, start, n, lower, upper, feasible=lambda v: True, closed=None, tol=1e-9, steps=60):
    """evaluate(v, True) -> objective, score, information; evaluate(v, False) -> objective, score.

    closed marks coordinates whose lower bound belongs to the parameter space (a probability of zero). Such a
    coordinate may rest on its bound only while its score points outward (Karush-Kuhn-Tucker). All others stay inside.

    1. An indefinite information matrix is replaced by its absolute spectrum, so the direction is always uphill.
    2. No coordinate moves by more than 1 per step; halving keeps every trial inside.
    3. A trial needs an Armijo increase. When the change is below floating-point resolution of the objective, the
       objective cannot decide, and the free score must at least halve instead.
    Returns the point, the number of steps and the mask of active bounds.
    """
    v = np.asarray(start, float).copy()
    closed = np.zeros(len(v), bool) if closed is None else np.asarray(closed, bool)
    above = lambda t: np.where(closed, t >= lower, t > lower)
    inside = lambda t: bool((above(t) & (t < upper)).all() and feasible(t))
    near = lambda t: np.flatnonzero(((t - lower <= 1e-3) & ~closed) | (upper - t <= 1e-3))
    if not np.isfinite(v).all():
        raise NotSolved("STALL")
    wall = near(v)                          # a start clipped to the box says nothing yet: test it from just inside
    v[wall] = np.clip(v[wall], lower[wall] + 2e-3, upper[wall] - 2e-3)
    if not inside(v):
        raise NotSolved("BOUNDARY", wall)
    for step in range(steps + 1):
        f, g, I = evaluate(v, True)
        if not np.isfinite(f) or not np.isfinite(g).all() or not np.isfinite(I).all():
            raise NotSolved("STALL")
        active = closed & (v <= lower) & (g < 0)
        free = np.flatnonzero(~active)
        size = np.max(abs(g[free]))
        if size / n <= tol:
            return v, step, active
        if step == steps:
            break
        J = I[np.ix_(free, free)]
        scale = np.sqrt(np.maximum(abs(np.diag(J)), 1e-8 * n))
        w, U = np.linalg.eigh(J / np.outer(scale, scale))
        w = np.where(w > 1e-10, w, np.maximum(abs(w), 1e-3))
        d = np.zeros_like(v)
        d[free] = U @ (U.T @ (g[free] / scale) / w) / scale
        d /= max(1., np.max(abs(d)))
        noise = 64 * np.finfo(float).eps * max(1., abs(f))
        for power in range(40):
            trial = v + .5 ** power * d
            trial = np.where(closed, np.maximum(trial, lower), trial)
            if not inside(trial):
                continue
            new, score = evaluate(trial, False)
            if not np.isfinite(new):
                continue
            rest = ~(closed & (trial <= lower) & (score < 0))
            if (new - f >= max(1e-4 * (g @ (trial - v)), noise)
                    or (abs(new - f) <= noise and np.max(abs(score[rest])) <= .5 * size)):
                v = trial
                break
        else:
            break
    index = near(v)
    raise NotSolved("BOUNDARY" if len(index) else "STALL", index)
