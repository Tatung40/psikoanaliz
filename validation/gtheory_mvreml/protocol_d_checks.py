"""Protocol D gates 1 and 4: analytic-gradient check on F1 and subset cross-check with core/multivariate_reml.py."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import core.gtheory_multivariate_reml as m
from core import multivariate_reml as old
D = 'validation/gtheory_mvreml'; out = {}
d = m._Design(pd.read_csv(f'{D}/F1.csv'), 'person', 'item', 'dim', 'y'); k = 2
S = [np.array([[.5, .1], [.1, .6]]), np.array([[.2, .05], [.05, .3]]), np.array([[.9, .2], [.2, .7]])]
G = d.neg2reml(*S, gradient=True)[2]; gap = 0.
for j in range(3):
    for a in range(k):
        for b in range(a, k):
            E = np.zeros((k, k)); E[a, b] = E[b, a] = 1e-6; SS = list(S)
            SS[j] = S[j] + E; fp = d.neg2reml(*SS)[0]; SS[j] = S[j] - E; fm = d.neg2reml(*SS)[0]
            num = (fp - fm) / 2e-6 / (1 if a == b else 2); gap = max(gap, abs(G[j][a, b] - num) / max(abs(num), 1e-12))
out['gate1_analytic_gradient_rel_gap_F1'] = gap; out['gate1_pass'] = gap <= 1e-6
df = pd.read_csv(f'{D}/F2.csv'); sub = df[df.person.isin(sorted(df.person.unique())[:18]) & df.item.isin(sorted(df.item.unique())[:6])]
a = old.multivariate(sub, 'person', 'item', 'dim', 'y'); b = m.fit(sub, 'person', 'item', 'dim', 'y')
old_ll = -a['diagnostics']['nll'] - (len(sub) - 3) / 2 * np.log(2 * np.pi)  # module reports nll without the 2pi constant? recorded both ways below
out['gate4'] = {'scores': len(sub), 'new_status': b['status'], 'new_reml_loglik': b['reml_loglik'], 'new_max_abs_gradient': b['max_abs_gradient'],
                'existing_module_nll': a['diagnostics']['nll'], 'max_abs_matrix_gap': float(max(np.abs(b[x] - a['matrices'][y]).max() for x, y in (('universe', 'universe'), ('item', 'facet'), ('residual', 'residual'))))}
## compare on the same exact objective: evaluate the new objective at the existing module's matrices
out['gate4']['existing_module_min_eigenvalues'] = {x: float(np.linalg.eigvalsh(a['matrices'][x])[0]) for x in a['matrices']}
out['gate4']['new_module_min_eigenvalues'] = b['min_eigenvalues']
ds = m._Design(sub, 'person', 'item', 'dim', 'y')
try:
    ll_old_exact = -ds.neg2reml(a['matrices']['universe'], a['matrices']['facet'], a['matrices']['residual'])[0] / 2
except np.linalg.LinAlgError:
    ll_old_exact = None  # singular (boundary) matrix: outside the interior objective's domain
out['gate4']['existing_module_point_exact_loglik'] = ll_old_exact
out['gate4']['pass'] = bool(b['status'] == 'INTERIOR REML' and ll_old_exact is not None and b['reml_loglik'] >= ll_old_exact - 1e-9)
json.dump(out, open(f'{D}/protocol_d_checks.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)); print(json.dumps(out, indent=1, default=str))
