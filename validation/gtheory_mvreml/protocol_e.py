"""Protocol E1 (boundary refusal, matrix agreement, constrained KKT) and E2 (interior stationarity, Hessian)."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import core.gtheory_multivariate_reml as m
from core import multivariate_reml as old
D = 'validation/gtheory_mvreml'; out = {}

def dense_reml_and_grad(df, Sp, Si, Se):
    """Exact REML log-likelihood and dl/dSigma via dense V (valid for singular Sigma); independent of the MME code."""
    dims = list(pd.unique(df.dim)); K = len(dims); k = df.dim.map({d: j for j, d in enumerate(dims)}).to_numpy()
    p = pd.factorize(df.person)[0]; i = pd.factorize(df.item)[0]; e = pd.factorize(df.person + '|' + df.item)[0]; n = len(df)
    def Z(g): z = np.zeros((n, (g.max() + 1) * K)); z[np.arange(n), g * K + k] = 1; return z
    Zp, Zi, Ze = Z(p), Z(i), Z(e)
    blocks = [(Zp, p.max() + 1, Sp), (Zi, i.max() + 1, Si), (Ze, e.max() + 1, Se)]
    V = sum(z @ np.kron(np.eye(c), S) @ z.T for z, c, S in blocks)
    X = np.zeros((n, K)); X[np.arange(n), k] = 1; y = df.y.to_numpy()
    Vi = np.linalg.inv(V); XVX = X.T @ Vi @ X; Pm = Vi - Vi @ X @ np.linalg.solve(XVX, X.T @ Vi); Py = Pm @ y
    ll = -.5 * ((n - K) * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + np.linalg.slogdet(XVX)[1] + y @ Py)
    grads = []
    for z, c, S in blocks:  # dl/dS = 1/2 sum_blocks [Z_b' (Py Py' - P) Z_b]
        A = z.T @ (np.outer(Py, Py) - Pm) @ z
        grads.append(.5 * sum(A[b * K:(b + 1) * K, b * K:(b + 1) * K] for b in range(c)))
    return ll, grads

# E1 boundary
df = pd.read_csv(f'{D}/F2.csv'); sub = df[df.person.isin(sorted(df.person.unique())[:18]) & df.item.isin(sorted(df.item.unique())[:6])].reset_index(drop=True)
a = old.multivariate(sub, 'person', 'item', 'dim', 'y'); b = m.fit(sub, 'person', 'item', 'dim', 'y')
lam, V = np.linalg.eigh(a['matrices']['facet']); lam[0] = 0.; Si = V @ np.diag(lam) @ V.T; v = V[:, 0]
ll, (gp, gi, ge) = dense_reml_and_grad(sub, a['matrices']['universe'], Si, a['matrices']['residual'])
gi_face = gi - (v @ gi @ v) * np.outer(v, v); n = len(sub)
scale = max(1, max(np.abs(a['matrices'][x]).max() for x in a['matrices']))
gap = max(np.abs(b[x] - a['matrices'][y]).max() for x, y in (('universe', 'universe'), ('item', 'facet'), ('residual', 'residual')))
E1 = {'refusal': b['status'] == 'NOT CERTIFIED', 'matrix_agreement': gap <= 1e-4 * scale,
      'constrained_KKT_free': max(np.abs(gp).max(), np.abs(ge).max(), np.abs(gi_face).max()) / n <= 1e-6,
      'outward_nonascent': float(v @ gi @ v) <= 1e-8}
out['E1'] = {'gates': {k: bool(x) for k, x in E1.items()}, 'passed': all(E1.values()), 'matrix_gap': gap, 'n': n, 'boundary_loglik_dense': ll,
             'free_gradient_max_per_obs': max(np.abs(gp).max(), np.abs(ge).max(), np.abs(gi_face).max()) / n,
             'outward_derivative': float(v @ gi @ v), 'eigenvalues_item': lam.tolist(), 'refused_fit_loglik': b['reml_loglik']}

# E2 interior: stationarity and Hessian in log-Cholesky coordinates (FD Jacobian of the analytic gradient)
for name in ('F1', 'F2'):
    dd = pd.read_csv(f'{D}/{name}.csv'); r = m.fit(dd, 'person', 'item', 'dim', 'y'); des = m._Design(dd, 'person', 'item', 'dim', 'y')
    k = des.K; t = k * (k + 1) // 2; x = np.concatenate([m._unchol(r[s]) for s in ('universe', 'item', 'residual')])
    def grad(x):
        G = des.neg2reml(*[(L := m._chol(x[j * t:(j + 1) * t], k)) @ L.T for j in range(3)], gradient=True)[2]; o = []
        for j in range(3):
            L = m._chol(x[j * t:(j + 1) * t], k); dL = 2 * G[j] @ L; dL[np.diag_indices(k)] *= np.diag(L); o.append(dL[np.tril_indices(k)])
        return np.concatenate(o)
    H = np.array([(grad(x + e) - grad(x - e)) / 2e-5 for e in np.eye(len(x)) * 1e-5]); ev = np.linalg.eigvalsh((H + H.T) / 2)
    E2 = {'stationarity': float(np.abs(grad(x)).max()) <= 1e-4, 'hessian_symmetric': float(np.abs(H - H.T).max() / np.abs(H).max()) <= 1e-4,
          'hessian_pd_for_minus2l': float(ev.min()) > 0}
    out['E2_' + name] = {'gates': {kk: bool(vv) for kk, vv in E2.items()}, 'passed': all(E2.values()), 'max_gradient': float(np.abs(grad(x)).max()),
                         'asymmetry': float(np.abs(H - H.T).max() / np.abs(H).max()), 'eig_min': float(ev.min()), 'condition': float(ev.max() / ev.min())}
ex = json.load(open(f'{D}/exact_objective_results.json'))
out['E2_exact_R_objective_reused'] = {n_: ex[n_]['passed'] for n_ in ('F1', 'F2')}
out['all_passed'] = out['E1']['passed'] and out['E2_F1']['passed'] and out['E2_F2']['passed'] and all(out['E2_exact_R_objective_reused'].values())
json.dump(out, open(f'{D}/protocol_e_results.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(out, indent=1, default=str))
