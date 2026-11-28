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
                bis = I.bisector(direct, 'A', 'C'); rb = pd.DataFrame(r['bisector']).iloc[0]
                out[ck] = dict(chain=cmp([ch['A'], ch['B']], [rc.A, rc.B], TOL_CONST), chain_reverse=cmp([chr_['A'], chr_['B']], [rr.A, rr.B], TOL_CONST),
                               bisector=cmp([bis['A'], bis['B']], [rb.A, rb.B], TOL_CONST), bisector_paths=bis['paths'])
            else:
                out[ck] = dict(status='R ERROR', r=str(r)[:400])
    return out

if __name__ == '__main__':
    R = load(sys.argv[1])
    print(json.dumps(dict(ctt=ctt(R), irt=irt(R)), indent=1, default=float))
