"""Final-cycle comparison against the separately registered R reference (reference_final.R).

Predeclared tolerances (not relaxed after seeing results):
- simultaneous linking (equateMultiple multiec) A/B: 1e-6
- kernel equating (kequate) bandwidths: 1e-6; equated scores: 1e-5 (R uniroot tol 1e-6)
- polytomous chain (plink) constants: 1e-5 (printed to 6 decimals); TSE/OSE tables: 1e-4 (rounded output)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core import equating_irt as I, equating_kernel as K
from core.equating_ctt import bifreq
F = Path(__file__).with_name('fixtures')
TOL = dict(multi=1e-6, h=1e-6, eq=1e-5, const=1e-5, table=1e-4)


def load(path):
    return {l.split(' ', 1)[0]: json.loads(l.split(' ', 1)[1]) for l in open(path)}


def cmp(v, r, tol):
    d = float(np.max(np.abs(np.asarray(v, float) - np.asarray(r, float))))
    return dict(status='PASS' if d <= tol else 'FAIL', max_abs=d, tol=tol)


def multi_forms(variant):
    d = pd.read_csv(F / 'irt_multi.csv')
    def item(r):
        if variant == '3PL':
            return I.Item('drm', [r.a, r.b, r.c], r.item)
        if variant == '2PL':
            return I.Item('drm', [r.a, r.b, 0], r.item)
        return I.Item('drm', [1 / 1.7, r.b, 0], r.item)   # R 1PL: Dscrmn absent, D = 1
    return [[item(r) for r in d[d.form == f].itertuples()] for f in 'ABC']


def simultaneous(R):
    out = {}
    for v in ('3PL', '2PL', '1PL'):
        forms = multi_forms(v)
        for m in I.SIMULTANEOUS:
            for base in (1, 2):
                key = f'multi_{v}_{m}_base{base}'
                r = R[key]
                py = I.simultaneous(forms, base - 1, m)
                ra, rb = [r['A'][k] for k in 'ABC'], [r['B'][k] for k in 'ABC']
                res = cmp(np.r_[py['A'], py['B']], np.r_[ra, rb], TOL['multi']) | dict(
                    r_convergence=r['convergence'] if r['convergence'] != {} else None, objective=py['objective'])
                if m in ('irf', 'trf'):
                    res['objective_at_R'] = I.simultaneous(forms, base - 1, m, at=(ra, rb))
                    if res['status'] == 'FAIL' and res['r_convergence'] not in (0, None) and res['objective'] < res['objective_at_R']:
                        res['status'] = 'LIMITED: R nlminb did not converge; Python objective lower'
                out[key] = res
            # common-scale invariance: base-2 constants equal base-1 constants composed with the A->B link
            b1, b2 = I.simultaneous(forms, 0, m), I.simultaneous(forms, 1, m)
            to_b = I.inverse(dict(A=b1['A'][1], B=b1['B'][1]))
            comp = [I.compose(dict(A=b1['A'][t], B=b1['B'][t]), to_b) for t in range(3)]
            out[f'multi_{v}_{m}_base_invariance'] = dict(max_abs=float(max(max(abs(c['A'] - b2['A'][t]), abs(c['B'] - b2['B'][t])) for t, c in enumerate(comp))))
        out[f'multi_{v}_lik_without_covariance'] = dict(status='R ERROR (requires item covariance)', r=R[f'multi_{v}_lik_without_covariance'])
    return out


def kernel(R):
    out = {}
    eu = pd.read_csv(F / 'ctt_eg_unequal.csv')
    rx = np.bincount(eu.score[eu.form == 'X'], minlength=21); ry = np.bincount(eu.score[eu.form == 'Y'], minlength=21)
    sg = pd.read_csv(F / 'ctt_sg.csv'); P = bifreq(sg.x, sg.y, 20, 20)
    cb = pd.read_csv(F / 'ctt_cb.csv'); g1, g2 = cb[cb.group == 1], cb[cb.group == 2]
    P12, P21 = bifreq(g1.x, g1.y, 20, 20), bifreq(g2.x, g2.y, 20, 20)
    ne = pd.read_csv(F / 'ctt_neat.csv'); p, q = ne[ne.group == 'P'], ne[ne.group == 'Q']
    PP, QQ = bifreq(p.total, p.anchor, 20, 8), bifreq(q.total, q.anchor, 20, 8)
    args = dict(EG=dict(r=rx / rx.sum(), s=ry / ry.sum(), N=rx.sum(), M=ry.sum()),
                SG=dict(P=P / P.sum(), N=len(sg)),
                CB=dict(P12=P12 / P12.sum(), P21=P21 / P21.sum(), N=len(g1), M=len(g2)),
                NEAT_PSE=dict(P=PP / PP.sum(), Q=QQ / QQ.sum(), N=len(p), M=len(q)),
                NEAT_CE=dict(P=PP / PP.sum(), Q=QQ / QQ.sum(), N=len(p), M=len(q)))
    for kern in K.KERNELS:
        for des in K.DESIGNS:
            key = f'ke_{des}_{kern}'; r = R[key]
            py = K.kernel_equate(des, kernel=kern, **args[des])
            hd = float(max(abs(py['h'][k] - r['h'][k]) for k in py['h']))
            e = cmp(py['eqYx'], r['eqYx'], TOL['eq'])
            out[key] = dict(status='PASS' if e['status'] == 'PASS' and hd <= TOL['h'] else 'FAIL',
                            eqYx_max_abs=e['max_abs'], h_max_abs=hd)
    return out


TH = np.linspace(-4, 4, 41); W = np.exp(-TH ** 2 / 2); W /= W.sum()
ORDER = ('mean/mean', 'mean/sigma', 'haebara', 'stocking-lord')


def _raw(lines):
    vals, cur = {}, None
    for line in lines:
        if line.startswith('$'):
            cur = line.strip('$`'); vals[cur] = []
        elif line.strip() and not line.strip().startswith('A'):
            p = line.split(); vals[cur].append((float(p[-2]), float(p[-1])))
    return vals


def poly_forms(model):
    g = pd.read_csv(F / ('irt_grm3.csv' if model == 'GRM' else 'irt_gpcm3.csv'))
    m = model.lower()
    def item(r):
        k = int(r.ncat) - 1
        return I.Item(m, [r.a] + [getattr(r, f'b{j}') for j in range(1, k + 1)], r.item)
    return {f: [item(r) for r in z.itertuples()] for f, z in g.groupby('form')}


def chain_tables(forms, method='stocking-lord'):
    """plink multi-group: Y onto X (Y/X*), Z onto Y (Z/Y); Z reaches X by composing the chain."""
    yx = I.link(forms['Y'], forms['X'], TH, W)[method]
    zy = I.link(forms['Z'], forms['Y'], TH, W)[method]
    zx = I.compose(zy, yx)
    on_x = dict(X=forms['X'], Y=[i.to_base(yx['A'], yx['B']) for i in forms['Y']],
                Z=[i.to_base(zx['A'], zx['B']) for i in forms['Z']])
    return yx, zy, zx, on_x


def polytomous_chain(R):
    out = {}
    for model in ('GRM', 'GPCM'):
        r = R[f'plink_chain_{model}']; forms = poly_forms(model)
        vals = _raw(r['constants'])
        for name, fx, fy in (('Y/X*', 'Y', 'X'), ('Z/Y', 'Z', 'Y')):
            L = I.link(forms[fx], forms[fy], TH, W)
            d = max(max(abs(L[m]['A'] - vals[name][i][0]), abs(L[m]['B'] - vals[name][i][1])) for i, m in enumerate(ORDER))
            out[f'plink_chain_{model}:{name}'] = dict(status='PASS' if d <= TOL['const'] else 'FAIL', max_abs=d)
        yx, zy, zx, on_x = chain_tables(forms)
        t = pd.DataFrame(r['tse']); t = t[t.theta.notna() & (t.theta > -40)]
        d_th, d_eq = [], []
        for _, row in t.iterrows():
            th = row.theta
            d_th.append(abs(I.tcc(on_x['X'], [th])[0] - row.X))
            for f in 'YZ':
                d_eq.append(abs(I.tcc(on_x[f], [th])[0] - row[f]))
        ts = {f: I.true_score(on_x['X'], on_x[f]) for f in 'YZ'}
        sel = t.X.astype(int).to_numpy()
        d_tab = max(float(np.max(np.abs(ts[f]['y_equivalent'][sel] - t[f].to_numpy(float)))) for f in 'YZ')
        d_theta = float(np.nanmax(np.abs(ts['Y']['theta'][sel] - t.theta.to_numpy(float))))
        out[f'plink_chain_{model}:TSE'] = dict(status='PASS' if max(d_tab, d_theta) <= TOL['table'] else 'FAIL',
                                               table_max_abs=d_tab, theta_max_abs=d_theta, tcc_at_R_theta=float(max(d_eq + d_th)), rows=len(t))
        o = pd.DataFrame(r['ose']['scores'])
        diffs = []
        for f in 'YZ':
            py = I.observed_score(on_x['X'], on_x[f], (TH, W), (TH, W), w1=.5)['y_equivalent']
            s = o.X.astype(int).to_numpy(); s = s[s >= 1]
            diffs.append(float(np.max(np.abs(py[s] - o.set_index('X').loc[s, f].to_numpy(float)))))
        out[f'plink_chain_{model}:OSE'] = dict(status='PASS' if max(diffs) <= TOL['table'] else 'FAIL', max_abs=max(diffs),
                                               scope='scores 1..max (score-0 boundary convention closed earlier)')
    return out


if __name__ == '__main__':
    R = load(sys.argv[1])
    print(json.dumps(dict(versions=R['versions'], tolerances=TOL, simultaneous=simultaneous(R), kernel=kernel(R),
                          polytomous_chain=polytomous_chain(R)), indent=1, default=float))
