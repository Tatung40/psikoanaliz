"""Physical variance checks for a reduced REML fit. No fitting or clipping."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu


def verify(df, names, original, candidate, kernel_min):
    """P is the residual precision. For K_j=Z_j Z_j', use
    tr(P K_i P K_j)=||Z_i' P Z_j||_F^2, including the residual K=I.
    Solve in column batches, avoiding dense observation covariance matrices.
    """
    if not candidate.get("regular") or kernel_min <= 1e-10:
        return dict(passed=False, reason=candidate.get("reason", "Reduced fit or kernel rank"))
    n = len(df)
    values = candidate["variance"]
    v = np.array([values[key] for key in names], float)
    active = v == 0
    zeros = [k for k, a in zip(names, active) if a]
    gap = candidate["logLik"] - original
    if (set(values) != set(names) or not zeros or set(zeros) != set(candidate["zero"])
            or active[-1] or "p" in zeros or np.any(v < 0)
            or not np.isfinite(v).all() or not np.isfinite(gap) or gap < -1e-6):
        return dict(passed=False, reason="Variance face or likelihood mismatch")
    y = (df.score.to_numpy(float) - df.score.mean()) / df.score.std(ddof=0)
    Z = []
    for term in names[:-1]:
        c = pd.factorize(pd.MultiIndex.from_frame(df[term.split(":")]))[0]
        Z.append(sparse.csc_matrix((np.ones(n), (np.arange(n), c))))
    Z.append(sparse.eye(n, format="csc"))
    free = np.flatnonzero(~active)
    # Mixed model equations with an unpenalized intercept.
    X = sparse.hstack([np.ones((n, 1))] + [Z[i] for i in free[:-1]], format="csc")
    penalty = np.concatenate([[0.]] + [np.full(Z[i].shape[1], v[-1]/v[i]) for i in free[:-1]])
    solve = splu((X.T @ X + sparse.diags(penalty)).tocsc()).solve

    def project(b):
        return (b - X @ solve(X.T @ b)) / v[-1]

    py = project(y)
    W = np.column_stack([z @ (z.T @ py) for z in Z])
    grad = W.T @ py
    trace = np.zeros((len(Z), len(Z)))
    for i, z in enumerate(Z):
        for start in range(0, z.shape[1], 64):
            b = z[:, start:start+64].toarray()
            pb = project(b)
            grad[i] -= np.sum(b*pb)
            if not active[i]:
                for j in free[free <= i]:
                    trace[i, j] += np.sum((Z[j].T @ pb)**2)
                    trace[j, i] = trace[i, j]
    grad *= .5
    h = W[:, free].T @ project(W[:, free]) - .5*trace[np.ix_(free, free)]
    ev = np.linalg.eigvalsh((h+h.T)/2)
    kkt = float(max(abs(grad[free]).max(), grad[active].max()) / n)
    condition = float(ev[-1]/ev[0]) if ev[0] > 0 else None
    # Strict complementarity makes the free-face curvature sufficient locally.
    passed = (np.isfinite(grad).all() and np.all(grad[active] < 0) and kkt <= 1e-5
              and condition is not None and condition <= 1e8)
    return dict(passed=bool(passed), boundary_components=zeros, logLik_gain=gap,
                boundary_scores=grad[active].tolist(), KKT_per_observation=kkt,
                free_Hessian_min=float(ev[0]), free_Hessian_condition=condition,
                projected_kernel_min=float(kernel_min), scope="Local constrained REML point only")
