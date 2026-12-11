"""Opt-in D4 candidate. Never imported by production until the validation gate passes.

Independent setulb states adapted from the archived ChatGPT prototype. Unlike
that prototype, use actual prepared mirt likelihoods/priors and scipy defaults.
"""
from contextlib import contextmanager
import hashlib
import inspect
import textwrap
import numpy as np
from scipy.optimize import _lbfgsb, minimize
from scipy.special import xlogy, xlog1py

def closure(fun):
    return dict(zip(fun.__code__.co_freevars, (c.cell_contents for c in fun.__closure__ or ())))

def exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), "bitwise mismatch"

def grouped(problems, X, ids, verify):
    # Derive the layout, sufficient statistics and prior objects from mirt's
    # own closures, not the synthetic prototype's different MAP objective.
    inner = [closure(problems[i][2]) for i in ids]
    base = [closure(v["objective"]) for v in inner]
    assert all(v["unidimensional"] and v["ordinary"] and v["has_guessing"] and v["has_upper"]
               and not v["fixed_slope"] and v["n_slopes"] == 1 for v in base)
    points = base[0]["points"]
    assert all(np.array_equal(v["points"], points) for v in base)
    epsilon = base[0]["epsilon"]
    assert all(v["epsilon"] == epsilon for v in base)
    observed = np.stack([v["observed"] for v in base])
    correct = np.stack([v["correct"] for v in base])
    incorrect = np.stack([v["incorrect"] for v in base])
    a, b, c, d = (X[:, k, None] for k in range(4))
    z = a * (points - b)
    tail = np.exp(-np.abs(z))
    tail /= 1.0 + tail
    positive = z >= 0.0
    failure = np.where(positive, tail, 1.0 - tail)
    p = np.where(positive, d - (d - c) * tail, c + (d - c) * tail)
    active = (p > epsilon) & (p < 1.0 - epsilon)
    np.clip(p, epsilon, 1.0 - epsilon, out=p)
    losses = -np.sum(xlogy(correct, p) + xlog1py(incorrect, -p), axis=1)
    residual = observed * p - correct
    score = np.divide(residual, p * (1.0 - p), out=np.zeros_like(p), where=active)
    common = score * (d - c) * tail * (1.0 - tail)
    gradient = np.empty_like(X)
    # Preserve the original per-item BLAS dot/reduction order. einsum or
    # grouped matrix multiplication is deliberately not substituted.
    for row in range(len(ids)):
        gradient[row, :1] = (points - X[row, 1]).T @ common[row]
        gradient[row, 1] = -X[row, 0] * common[row].sum()
        gradient[row, 2] = failure[row] @ score[row]
        gradient[row, 3] = np.where(positive[row], 1.0 - tail[row], tail[row]) @ score[row]
    log_prior = np.zeros(len(ids))
    terms = inner[0]["terms"]
    for term_index, (segment, name, prior) in enumerate(terms):
        assert segment.stop - segment.start == 1
        for item in inner:
            seg, nm, pr = item["terms"][term_index]
            assert seg == segment and nm == name and type(pr) is type(prior) and vars(pr) == vars(prior)
        values = X[:, segment]
        # Preserve one-coordinate summation and parameter-order accumulation.
        log_prior += np.sum(prior.log_pdf(values), axis=1)
        gradient[:, segment] -= prior.grad_log_pdf(values)
    losses = losses - log_prior
    if verify:
        for row, item in enumerate(ids):
            f, g = problems[item][2](X[row])
            exact(np.asarray(f), np.asarray(losses[row]))
            exact(np.asarray(g), gradient[row])
    return losses, gradient

class State:
    def __init__(self, problem, ftol, maxiter):
        x, bounds, _, analytic = problem
        assert analytic and x.shape == (4,)
        self.x = np.clip(np.asarray(x, dtype=float), *np.asarray(bounds).T)
        self.lo, self.hi = np.asarray(bounds, float).T.copy()
        self.nbd = np.full(4, 2, np.int32)
        self.f = np.array(0.); self.g = np.zeros(4)
        self.wa = np.zeros(2 * 10 * 4 + 5 * 4 + 11 * 100 + 80)
        self.iwa = np.zeros(12, np.int32); self.task = np.zeros(2, np.int32)
        self.ln = np.zeros(2, np.int32); self.lsave = np.zeros(4, np.int32)
        self.isave = np.zeros(44, np.int32); self.dsave = np.zeros(29)
        self.ftol = ftol; self.maxiter = maxiter
        self.nit = 0; self.nfev = 0; self.trace = []
        self.last = None

    def step(self):
        _lbfgsb.setulb(10, self.x, self.lo, self.hi, self.nbd, self.f, self.g,
                      self.ftol / np.finfo(float).eps, 1e-5, self.wa, self.iwa,
                      self.task, self.lsave, self.isave, self.dsave, 20, self.ln)

def solve(problems, ftol, maxiter, verify):
    states = [State(p, ftol, maxiter) for p in problems]
    active = list(range(len(states)))
    while active:
        request, next_active = [], []
        for i in active:
            s = states[i]; s.step()
            if s.task[0] == 3:
                if s.last is None or not np.array_equal(s.last, s.x):
                    request.append(i)
                next_active.append(i)
            elif s.task[0] == 1:
                s.nit += 1
                if s.nit >= maxiter:
                    s.task[:] = [5, 504]
                elif s.nfev > 15000:
                    s.task[:] = [5, 502]
                next_active.append(i)
        if request:
            f, g = grouped(problems, np.stack([states[i].x for i in request]), request, verify)
            for row, i in enumerate(request):
                s = states[i]; s.f[()] = f[row]; s.g[:] = g[row]
                s.last = s.x.copy(); s.nfev += 1
                if verify:
                    s.trace.append((s.x.copy(), float(s.f), s.g.copy()))
        active = next_active
    if verify:
        for problem, state in zip(problems, states):
            trace = []
            def fun(x):
                f, g = problem[2](x)
                trace.append((x.copy(), float(f), g.copy()))
                return f, g
            result = minimize(fun, problem[0], jac=True, bounds=problem[1],
                              method="L-BFGS-B", options={"ftol": ftol, "maxiter": maxiter})
            assert len(trace) == len(state.trace)
            for left, right in zip(trace, state.trace):
                for a, b in zip(left, right):
                    exact(a, b)
            for a, b in ((result.x, state.x), (result.fun, float(state.f)),
                         (result.jac, state.g), (result.nit, state.nit),
                         (result.nfev, state.nfev),
                         (result.status, 0 if state.task[0] == 4 else 1 if state.nit >= maxiter or state.nfev > 15000 else 2)):
                exact(a, b)
    return [s.x for s in states]

def batched_step(self, model, responses, posterior_weights, verify):
    from mirt.estimation._em_context import EMFitContext
    from mirt.models.dichotomous import FourParameterLogistic
    assert type(model) is FourParameterLogistic
    assert self.n_jobs == 1 and self._tied is None and not model._free_parameter_restrictions
    assert self._prior_penalty is not None and not model.is_polytomous
    context = self._fit_context
    assert context is not None and context.responses is responses
    correct, observed = context.expected_counts(posterior_weights)
    problems = [self._item_objective(model, i, responses, posterior_weights,
                self._quadrature.nodes, r_k=correct[i], n_k_valid=observed[i])
                for i in range(model.n_items)]
    assert all(p[2] is not None for p in problems)
    optimized = solve(problems, self._item_optim_ftol(precise=True),
                      self.item_optim_maxiter, verify)
    for i, values in enumerate(optimized):
        self._set_item_params(model, i, values)

@contextmanager
def candidate(verify=False):
    from mirt.estimation.em import EMEstimator
    original = EMEstimator._m_step
    def step(self, model, responses, posterior_weights):
        return batched_step(self, model, responses, posterior_weights, verify)
    EMEstimator._m_step = step
    try:
        yield
    finally:
        EMEstimator._m_step = original
