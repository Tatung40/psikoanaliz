"""Gap-closure comparison against the separately registered R reference (reference_gap.R)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core import equating_ctt as C, equating_irt as I
F = Path(__file__).with_name('fixtures')
TOL_CTT, TOL_CONST = 1e-9, 1e-6   # predeclared: equate/equateIRT print full double precision

def load(path):
    return {l.split(' ', 1)[0]: json.loads(l.split(' ', 1)[1]) for l in open(path)}

def cmp(v, r, tol):
    d = float(np.max(np.abs(np.asarray(v, float) - np.asarray(r, float))))
    return dict(status='PASS' if d <= tol else 'FAIL', max_abs=d)

def ctt(R):
    out = {}
    eg = pd.read_csv(F / 'ctt_eg.csv'); fx, fy = C.freq(eg.score[eg.form == 'X'], 20), C.freq(eg.score[eg.form == 'Y'], 25)
    if 'yx' in R.get('ctt_eg_loglinear3_hp_eps1e-12', {}):
        out['ctt_eg_loglinear3_hp_eps1e-12'] = cmp(C.equate_groups(fx, fy, 'equipercentile', 3)['yx'], R['ctt_eg_loglinear3_hp_eps1e-12']['yx'], TOL_CTT)
    eu = pd.read_csv(F / 'ctt_eg_unequal.csv'); ux, uy = C.freq(eu.score[eu.form == 'X'], 20), C.freq(eu.score[eu.form == 'Y'], 20)
    for t in C.TYPES:
        out[f'ctt_egu_{t}'] = cmp(C.equate_groups(ux, uy, t)['yx'], R[f'ctt_egu_{t}']['yx'], TOL_CTT)
    sg = pd.read_csv(F / 'ctt_sg.csv')
    out['ctt_sg_circle-arc'] = cmp(C.single_group(C.bifreq(sg.x, sg.y, 20, 20), 'circle-arc')['yx'], R['ctt_sg_circle-arc']['yx'], TOL_CTT)
    ne = pd.read_csv(F / 'ctt_neat.csv'); P, Q = ne[ne.group == 'P'], ne[ne.group == 'Q']
    tx, ty = C.bifreq(P.total, P.anchor, 20, 8), C.bifreq(Q.total, Q.anchor, 20, 8)
    for m in C.NEAT_SUPPORT['circle-arc']:
        k = f"ctt_neat_circle-arc_{m.replace(' ', '').replace('/', '')}"
        out[k] = cmp(C.neat(tx, ty, 'circle-arc', m, w1=.5)['yx'], R[k]['yx'], TOL_CTT) if 'yx' in R[k] else dict(status='NO R REFERENCE', r=R[k])
    for t in ('mean', 'linear'):
        out[f'ctt_neat_{t}_levine_external'] = cmp(C.neat(tx, ty, t, 'levine', w1=.5, internal=False)['yx'], R[f'ctt_neat_{t}_levine_external']['yx'], TOL_CTT)
    out['ctt_neat_linear_levine_lts_external'] = cmp(C.neat(tx, ty, 'linear', 'levine', internal=False, lts=True)['yx'], R['ctt_neat_linear_levine_lts_external']['yx'], TOL_CTT)
    cb = pd.read_csv(F / 'ctt_cb.csv'); g1, g2 = cb[cb.group == 1], cb[cb.group == 2]
    t1, t2 = C.bifreq(g1.x, g1.y, 20, 20), C.bifreq(g2.x, g2.y, 20, 20)
    for t in ('mean', 'linear'):
        out[f'ctt_cb_{t}'] = cmp(C.counterbalanced(t1, t2, t)['yx'], R[f'ctt_cb_{t}']['yx'], TOL_CTT) if 'yx' in R[f'ctt_cb_{t}'] else dict(status='NO R REFERENCE', r=R[f'ctt_cb_{t}'])
    out['ctt_cb_equipercentile'] = dict(status='R OUTPUT RECORDED', r=str(R['ctt_cb_equipercentile'])[:300])
    return out

def multi_forms(variant):
    d = pd.read_csv(F / 'irt_multi.csv'); out = {}
    for f in ('A', 'B', 'C'):
        z = d[d.form == f]
        if variant == '1PL':
            out[f] = [I.Item('drm', [1., b, 0.], i) for b, i in zip(z.b, z['item'])]
        else:
            out[f] = [I.Item('drm', [1.7 * a, b, c], i) for a, b, c, i in zip(z.a, z.b, z.c, z['item'])]
    return out

EMAP = {'mean-mean': 'mean/mean', 'mean-gmean': 'mean/gmean', 'mean-sigma': 'mean/sigma', 'Haebara': 'haebara', 'Stocking-Lord': 'stocking-lord'}

def irt(R):
    g = R['eirt_gauss_quad']; th, w = np.asarray(g['nodes']), np.asarray(g['weights'])
    out = {}
    for v in ('3PL', '1PL'):
        forms = multi_forms(v); rasch = v == '1PL'
        for em, pm in EMAP.items():
            key = f'eirt_{v}_direct_{em}'
            if 'error' in R.get(key, {'error': 1}):
                out[key] = dict(status='R ERROR', r=R.get(key)); continue
            m = pm if not rasch else {'haebara': 'haebara (A=1)', 'stocking-lord': 'stocking-lord (A=1)'}.get(pm, 'mean (A=1)')
            if rasch and pm in ('mean/mean', 'mean/sigma', 'mean/gmean'):
                m = 'mean (A=1)'
            direct = I.network(forms, m, th, w, D=1., rasch=rasch)
            diffs = []
            for name, ref in R[key].items():
                a, b = name.split('.'); py = direct[(a, b)]
                diffs.append(max(abs(py['A'] - ref['A']), abs(py['B'] - ref['B'])))
            out[key] = dict(status='PASS' if max(diffs) <= TOL_CONST else 'FAIL', max_abs=max(diffs), links=len(diffs))
            ck = f'eirt_{v}_chain_bisector_{em}'
            r = R.get(ck, {})
            if 'chain' in r:
                ch = I.chain(direct, ['A', 'B', 'C']); rc = pd.DataFrame(r['chain']).iloc[0]
                chr_ = I.chain(direct, ['C', 'B', 'A']); rr = pd.DataFrame(r['chain_reverse']).iloc[0]
                bis = I.bisector(direct, 'A', 'C')
                out[ck] = dict(chain=cmp([ch['A'], ch['B']], [rc.A, rc.B], TOL_CONST), chain_reverse=cmp([chr_['A'], chr_['B']], [rr.A, rr.B], TOL_CONST),
                               bisector_paths=bis['paths'])
                if isinstance(r['bisector'], list):
                    rb = pd.DataFrame(r['bisector']); rb = rb[rb.path.astype(str).str.contains('bisector')].iloc[0] if 'path' in rb else rb.iloc[0]
                    out[ck]['bisector'] = cmp([bis['A'], bis['B']], [rb.A, rb.B], TOL_CONST)
                else:
                    out[ck]['bisector'] = dict(status='R ERROR', r=r['bisector'])
                if isinstance(r.get('tse'), list):
                    t = pd.DataFrame(r['tse']); X = [i.to_base(ch['A'], ch['B']) for i in forms['A']]
                    # equateIRT TSE (chain A->C): for each form-C true score, theta on C and the A-form TCC on the C scale.
                    th_r, sc = t.theta.to_numpy(float), t.C.to_numpy(float)
                    py_eq = I.tcc(X, th_r, D=1.); py_tc = I.tcc(forms['C'], th_r, D=1.)
                    out[ck]['tse'] = cmp(py_eq, t['A.as.C'].to_numpy(float), 1e-6) | dict(theta_inverts_C=float(np.max(np.abs(py_tc - sc))), rows=len(t))
            else:
                out[ck] = dict(status='R ERROR', r=str(r)[:400])
    return out

TH = np.linspace(-4, 4, 41); W = np.exp(-TH ** 2 / 2); W /= W.sum()
ORDER = ('mean/mean', 'mean/sigma', 'haebara', 'stocking-lord')

def _raw(lines):
    vals, cur = {}, None
    for line in lines:
        if line.startswith('$'):
            cur = line.strip('$`'); vals[cur] = []
        elif line.strip() and not line.strip().startswith('A'):
            p = line.split(); vals.setdefault(cur, []).append((float(p[-2]), float(p[-1])))
    return vals

def plink_groups(R):
    out = {}
    d = pd.read_csv(F / 'irt_multi.csv')
    f3 = {f: [I.Item('drm', [a, b, c], i) for a, b, c, i in zip(z.a, z.b, z.c, z['item'])] for f, z in d.groupby('form')}
    g = pd.read_csv(F / 'irt_grm3.csv')
    gf = {f: [I.Item('grm', [r.a, r.b1, r.b2, r.b3], r['item']) for _, r in z.iterrows()] for f, z in g.groupby('form')}
    for key, forms, pairs in (('plink_multi_3PL', f3, (('B/A*', 'B', 'A'), ('C/B', 'C', 'B'))), ('plink_multi_GRM', gf, (('Y/X*', 'Y', 'X'), ('Z/Y', 'Z', 'Y')))):
        vals = _raw(R[key]['raw'])
        for name, fx, fy in pairs:
            L = I.link(forms[fx], forms[fy], TH, W)
            d_ = max(max(abs(L[m]['A'] - vals[name][i][0]), abs(L[m]['B'] - vals[name][i][1])) for i, m in enumerate(ORDER))
            out[f'{key}:{name}'] = dict(status='PASS' if d_ <= 1e-5 else 'FAIL', max_abs=d_)
    a = pd.read_csv(F / 'act_nrm.csv')
    nf = {f: [I.Item('nrm', [r[f'a{k}'] for k in range(1, 6)] + [r[f'c{k}'] for k in range(1, 6)], r['item']) for _, r in a[a.form == f].iterrows()] for f in ('yr97', 'yr98')}
    P = np.asarray(R['nrm_prob']['prob']); th = P[:, 0]
    out['nrm_probabilities'] = cmp(np.hstack([nf['yr97'][0].probs(th), nf['yr97'][1].probs(th)]), P[:, 1:11], 1e-12)
    ax, ay = I.anchors(nf['yr97'], nf['yr98'])
    for sym in (False, True):
        r = _raw(['$x'] + R['nrm_explicit_grid']['sym' if sym else 'nonsym'][1:])['x'][2]  # Haebara row
        c = I.characteristic_curve(ax, ay, TH, W, method='haebara', symmetric=sym)
        out[f"nrm_haebara{'_sym' if sym else ''}"] = cmp([c['A'], c['B']], r, 1e-5) | dict(A=c['A'], B=c['B'])
    out['nrm_doc_example_default_weights'] = dict(status='RECORDED', r=R['nrm_doc_example'])
    return out

if __name__ == '__main__':
    R = load(sys.argv[1])
    print(json.dumps(dict(ctt=ctt(R), irt=irt(R), plink=plink_groups(R)), indent=1, default=float))
