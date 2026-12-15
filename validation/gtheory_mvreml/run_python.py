"""Python REML fits, balanced MoM identity and PRMSE/VAR for F1/F2 -> python_results.json."""
import json, sys, time, numpy as np, pandas as pd
sys.path.insert(0, '.')
from core.gtheory_multivariate_reml import fit, subscore_value
D = 'validation/gtheory_mvreml'; out = {}
for name in ('F1', 'F2'):
    df = pd.read_csv(f'{D}/{name}.csv'); t = time.process_time()
    r = fit(df, 'person', 'item', 'dim', 'y'); cpu = time.process_time() - t
    out[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
    out[name]['cpu_seconds'] = cpu
    out[name]['subscore_n10_equal_weights'] = subscore_value(r['universe'], r['residual'], 10).to_dict('list')
    if name == 'F1':
        # Protocol deviation (disclosed): production multivariate() refuses >100 persons (UI resource cap in
        # generalizability.prepare); its balanced matrix MoM formulas are applied verbatim here instead.
        y = df.pivot_table(index=['person', 'item'], columns='dim', values='y').to_numpy().reshape(df.person.nunique(), df.item.nunique(), -1)
        n, j, k = y.shape; mean = y.mean(axis=(0, 1)); p = y.mean(axis=1) - mean; f = y.mean(axis=0) - mean
        res = (y - y.mean(axis=1)[:, None, :] - y.mean(axis=0)[None, :, :] + mean).reshape(-1, k)
        ms_p = j * (p.T @ p) / (n - 1); ms_f = n * (f.T @ f) / (j - 1); ms_e = res.T @ res / ((n - 1) * (j - 1))
        m = {'universe': (ms_p - ms_e) / j, 'facet': (ms_f - ms_e) / n, 'residual': ms_e}
        out[name]['MoM'] = {k: v.tolist() for k, v in m.items()}
        out[name]['MoM_max_abs_gap'] = float(max(np.abs(r[a] - m[b]).max() for a, b in (('universe', 'universe'), ('item', 'facet'), ('residual', 'residual'))))
json.dump(out, open(f'{D}/python_results.json', 'w'), indent=1, default=str)
for n in out: print(n, out[n]['status'], 'loglik', out[n]['reml_loglik'], 'grad', out[n]['max_abs_gradient'], 'cpu', round(out[n]['cpu_seconds'], 2), 'MoMgap', out[n].get('MoM_max_abs_gap'))
