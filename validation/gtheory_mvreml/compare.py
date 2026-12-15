"""Apply the preregistered gates to python_results.json and r_results.json -> EVIDENCE.json."""
import json, numpy as np, sys
sys.path.insert(0, '.')
from core.gtheory_multivariate_reml import subscore_value
D = 'validation/gtheory_mvreml'; P = json.load(open(f'{D}/python_results.json')); R = json.load(open(f'{D}/r_results.json')); E = {}
rel = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(np.abs(np.asarray(b)), 1e-300)))
for n in ('F1', 'F2'):
    p, r = P[n], R[n]
    sig = max(np.abs(np.array(p[a]) - np.array(r[a])).max() / max(1, np.abs(np.array(r[a])).max()) for a in ('universe', 'item', 'residual'))
    same = subscore_value(r['universe'], r['residual'], 10)            # Python shortcut on R matrices
    ex = r['explicit_n10']; py = p['subscore_n10_equal_weights']
    g = {'R_convergence_0_pdHess': r['convergence'] == 0 and bool(r['pdHess']),
         'python_interior_gradient': p['max_abs_gradient'] <= 1e-4 and min(p['min_eigenvalues'].values()) > 1e-8,
         'Sigma_agreement': sig <= 1e-4, 'loglik': abs(p['reml_loglik'] - r['reml_loglik']) <= 1e-4,
         'PRMSE_VAR_formula_same_matrices': max(rel(same[k], ex[k]) for k in ('PRMSE_s', 'PRMSE_x', 'VAR')) <= 1e-10,
         'PRMSE_VAR_end_to_end': max(rel(py[k], ex[k]) for k in ('PRMSE_s', 'PRMSE_x', 'VAR')) <= 1e-3}
    if n == 'F1': g['balanced_REML_MoM_identity'] = p['MoM_max_abs_gap'] <= 1e-6 * max(1, max(np.abs(np.array(v)).max() for v in p['MoM'].values()))
    g = {k: bool(v) for k, v in g.items()}
    E[n] = {'gates': g, 'passed': all(g.values()), 'Sigma_max_rel_gap': sig, 'loglik_gap': p['reml_loglik'] - r['reml_loglik'],
            'formula_gap': max(rel(same[k], ex[k]) for k in ('PRMSE_s', 'PRMSE_x', 'VAR')), 'end_to_end_gap': max(rel(py[k], ex[k]) for k in ('PRMSE_s', 'PRMSE_x', 'VAR')),
            'python_cpu_seconds': p['cpu_seconds'], 'R_elapsed_seconds': r['elapsed_seconds'], 'PRMSE_VAR_python': py, 'R_versions': r['version']}
E['all_passed'] = all(E[n]['passed'] for n in ('F1', 'F2'))
json.dump(E, open(f'{D}/EVIDENCE.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
for n in ('F1', 'F2'): print(n, E[n]['passed'], E[n]['gates'], 'Sigma', E[n]['Sigma_max_rel_gap'], 'logLik', E[n]['loglik_gap'], 'formula', E[n]['formula_gap'], 'e2e', E[n]['end_to_end_gap'])
print('PRMSE/VAR F2', E['F2']['PRMSE_VAR_python'])
