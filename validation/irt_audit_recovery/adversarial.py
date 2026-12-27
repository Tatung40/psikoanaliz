"""Random adversarial search for the multidimensional person scores. All items of a case load on one direction, so the exact posterior is a
one-dimensional integral. Usage: PYTHONPATH=. python validation/irt_audit_recovery/adversarial.py DIMENSIONS SEED SECONDS"""
import sys
import time
import numpy as np
from scipy.special import log_expit, logsumexp
from core import irt_multidim_modes as M

q, seed, limit = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); rng = np.random.default_rng(seed); t = np.linspace(-14, 14, 56001); rows = []; start = time.time(); used = 0.
while time.time() - start < limit:
    kind = rng.choice(["nominal", "graded"]); J, K = int(rng.integers(1, 13)), int(rng.integers(2, 5)); X = rng.normal(size=(q, q + 2)); S = X @ X.T; D = np.diag(S) ** -.5
    S = S * D[:, None] * D; C = np.linalg.cholesky(S); v = rng.integers(-2, 3, q) + 1e-9 if rng.random() < .4 else rng.normal(size=q)
    if np.linalg.norm(v) < 1e-6: continue
    v = v / np.linalg.norm(v); w = np.linalg.solve(C.T, v); s = np.exp(rng.uniform(-3, rng.choice([1., 2., 3.5]), J)); y = rng.integers(0, K, J); f = np.zeros_like(t)
    if kind == "graded":
        A = s[:, None] * w; B = np.sort(rng.normal(0, 1.5, (J, K - 1)) * s[:, None], 1)[:, ::-1] - np.arange(K - 1) * 1e-3; b = np.c_[np.full(J, np.inf), B, np.full(J, -np.inf)]
        for j in range(J):
            hi, lo = b[j, y[j]], b[j, y[j] + 1]; f += log_expit(s[j] * t + hi) + log_expit(-s[j] * t - lo) + (np.log(-np.expm1(lo - hi)) if np.isfinite(hi - lo) else 0)
    else:
        k = np.sort(rng.normal(size=(J, K)), 1) if rng.random() < .5 else np.tile(np.arange(K), (J, 1)); a = s[:, None] * (k - k[:, :1]); A = a[:, :, None] * w
        B = np.c_[np.zeros(J), rng.normal(0, 2, (J, K - 1)) * s[:, None]]
        for j in range(J): z = t[:, None] * a[j] + B[j]; f += z[:, y[j]] - logsumexp(z, axis=1)
    g = f - t * t / 2; p = np.exp(g - g.max()); m = p.sum(); mu = p @ t / m; V = p @ (t - mu) ** 2 / m; logm = np.log(m * (t[1] - t[0]) / np.sqrt(2 * np.pi)) + g.max()
    mean = C @ v * mu; cov = S + (V - 1) * np.outer(C @ v, C @ v); P = np.linalg.inv(S); clock = time.time(); at = M.mode(kind, A, B, y, P); r = M.moments(kind, A, B, y, P, at); used += time.time() - clock
    e = np.nan if r is None else max(abs(r[0] - mean).max(), abs(np.sqrt(np.diag(r[1])) - np.sqrt(np.diag(cov))).max(), abs(r[1] - cov).max(), abs(r[2] - logm)); rows.append((e, np.nan if r is None else r[3], s.max()))
e, bound, steep = np.array(rows).T; none = np.isnan(e)
print(f"dimensions {q} seed {seed}: cases {len(e)}, withheld {none.sum()} ({(none & (steep < 10)).sum()} with every slope below 10), largest error {np.nanmax(e):.1e}, "
      f"largest bound {np.nanmax(bound):.1e}, errors above the bound {(e > bound + 2e-11).sum()}, {1000 * used / len(e):.0f} ms per person")
