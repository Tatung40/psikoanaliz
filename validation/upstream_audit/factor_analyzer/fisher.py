"""Independent one-factor diagnostic only. No upstream solver substitution."""

from base import np, x
from scipy.optimize import lsq_linear


def scoring(data, fixed=False, floor=0.005, limit=200):
    S = np.cov(data, rowvar=False, ddof=0)
    p = len(S)
    eye = np.eye(p)
    free = np.arange(int(fixed), 2 * p)
    u = np.r_[np.ones(p), np.full(p, 0.5)]
    if fixed:
        u[0] = 0.8
    lower = np.r_[np.full(p, -np.inf), np.full(p, floor)]
    u = np.maximum(u, lower)

    def evaluate(u):
        l = u[:p]
        V = np.outer(l, l) + np.diag(u[p:])
        C = np.linalg.cholesky(V)
        W = np.linalg.solve(C, eye)
        B = W @ S @ W.T
        loss = np.log(C.diagonal()).sum() + 0.5 * (np.trace(B) + p * np.log(2 * np.pi))
        D = [np.outer(e, l) + np.outer(l, e) for e in eye] + [np.diag(e) for e in eye]
        A = np.stack([(W @ D[j] @ W.T).ravel() for j in free], axis=1)
        return loss, A, (B - eye).ravel()

    for it in range(limit):
        loss, A, b = evaluate(u)
        if np.linalg.matrix_rank(A) < len(free):
            raise ValueError("rank")
        g = -0.5 * A.T @ b
        pg = u[free] - np.maximum(lower[free], u[free] - g)
        if abs(pg).max() < 1e-7:
            return -len(data) * loss, u, it, abs(pg).max()
        step = lsq_linear(A, b, bounds=(lower[free] - u[free], np.inf), method="bvls")
        assert step.success
        for j in range(50):
            v = u.copy()
            v[free] = np.maximum(lower[free], u[free] + step.x * 2.0**-j)
            if evaluate(v)[0] <= loss + 1e-4 * g @ (v - u)[free] + 1e-14:
                u = v
                break
        else:
            raise RuntimeError("line search")
    raise RuntimeError("iteration limit")


z = x[:, :4].copy()
near = z.copy()
near[:, 3] = z[:, 2] + 0.1 * z[:, 3]
for name, data in [("small", z / 10), ("fixed", z), ("bounded", near)]:
    ll, u, it, pg = scoring(data, name == "fixed", 0 if name == "fixed" else 0.005)
    r = np.loadtxt(name)
    err = abs(ll - r[0])
    print(
        name,
        "steps",
        it,
        "LL",
        ll,
        "error",
        err,
        "projected score",
        pg,
        "min residual",
        min(u[4:]),
    )
    assert err < 1e-5
    if name == "bounded":
        np.testing.assert_allclose(u, r[1:], atol=2e-5, rtol=0)
    else:
        np.testing.assert_allclose(
            np.outer(u[:4], u[:4]) + np.diag(u[4:]), r[3:19].reshape(4, 4), atol=2e-5
        )
    if name == "fixed":
        assert u[0] == 0.8
for data, limit, exc in [(z, 1, RuntimeError), (z[:, :2], 200, ValueError)]:
    try:
        scoring(data, limit=limit)
    except exc as e:
        print("rejection", e)
    else:
        raise AssertionError
