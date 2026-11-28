import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core import equating_irt as I
F = Path(__file__).with_name('fixtures')
TOL_CONST, TOL_TABLE = 1e-5, 1e-4   # predeclared: plink prints constants to 6 decimals; tables to >= 6 decimals
TH = np.linspace(-4, 4, 41); W = np.exp(-TH ** 2 / 2); W /= W.sum()
ORDER = ('mean/mean', 'mean/sigma', 'haebara', 'stocking-lord')

def dich(variant, prefix=''):
    d = pd.read_csv(F / 'irt_dich.csv'); out = {}
    for f in ('X', 'Y'):
        z = d[d.form == f]; a = np.ones(len(z)) if variant == '1PL' else z.a.to_numpy(); c = z.c.to_numpy() if variant == '3PL' else np.zeros(len(z))
        out[f] = [I.Item('drm', [ai, bi, ci], prefix + it) for ai, bi, ci, it in zip(a, z.b, c, z.item)]
    return out

def poly(model, prefix=''):
    d = pd.read_csv(F / 'irt_poly.csv'); out = {}
    for f in ('X', 'Y'):
        z = d[(d.model == model) & (d.form == f)]; items = []
        for _, r in z.iterrows():
            k = int(r.ncat)
            if model == 'NRM':
                p = [r[f'a{j}'] for j in range(k)] + [r[f'c{j}'] for j in range(k)]; m = 'nrm'
            else:
                p = [r.a] + [r[f'b{j+1}'] for j in range(k - 1)]; m = 'grm' if model == 'GRM' else 'gpcm'
            items.append(I.Item(m, p, prefix + r['item']))
        out[f] = items
    return out

def rconst(R, key):
    c = [v[0] for v in R[key]['constants']]
    return {m: dict(A=c[i], B=c[4 + i]) for i, m in enumerate(ORDER)}

def compare(R, key, forms, symmetric=False):
    ax, ay = I.anchors(forms['X'], forms['Y'])
    py = I.moment_methods(ax, ay)
    for m in ('haebara', 'stocking-lord'):
        py[m] = I.characteristic_curve(ax, ay, TH, W, method=m, symmetric=symmetric)
    rr = rconst(R, key); out = {}
    for m in ORDER:
        d = max(abs(py[m]['A'] - rr[m]['A']), abs(py[m]['B'] - rr[m]['B']))
        out[m] = dict(status='PASS' if d <= TOL_CONST else 'FAIL', max_abs=d, A=py[m]['A'], B=py[m]['B'])
    return out, py

def compare_equate(R, key, forms, sl):
    A, B = sl['A'], sl['B']; X = [i.to_base(A, B) for i in forms['X']]; Y = forms['Y']
    t = I.true_score(X, Y); rt = pd.DataFrame(R[key]['tse'])
    d_t = float(np.nanmax(np.abs(t['y_equivalent'][:len(rt)] - rt.Y.to_numpy(float))))
    # plink OSE: the supplied population (TH, W) is used for both groups on the base scale.
    o = I.observed_score(X, Y, (TH, W), (TH, W), w1=.5); ro = pd.DataFrame(R[key]['ose']['scores'])
    diff = o['y_equivalent'][:len(ro)] - ro.Y.to_numpy(float); d_o = float(np.max(np.abs(diff[1:])))
    return dict(TSE=dict(status='PASS' if d_t <= TOL_TABLE else 'FAIL', max_abs=d_t, n=len(rt)),
                OSE=dict(status='PASS' if d_o <= TOL_TABLE else 'FAIL', max_abs=d_o, n=len(ro) - 1, scope='scores 1..max',
                         lowest_score_convention=dict(python=float(o['y_equivalent'][0]), plink=float(ro.Y.iloc[0]),
                                                      note='plink fixes the lowest score to 0; Kolen-Brennan continuization kept')))

def rasch_equate(R, key, forms):
    L = I.link(forms['X'], forms['Y'], TH, W, rasch=True)['mean (A=1)']
    return compare_equate(R, key, forms, L) | dict(constants=L)

if __name__ == '__main__':
    R = {l.split(' ', 1)[0]: json.loads(l.split(' ', 1)[1]) for l in open(sys.argv[1])}
    res = {}
    cases = {f'dich_{v}': dich(v) for v in ('3PL', '2PL', '1PL')} | {f'poly_{m}': poly(m) for m in ('GRM', 'GPCM', 'PCM')}
    for name, forms in cases.items():
        for sym in (False, True):
            key = f"plink_{name}{'_sym' if sym else ''}"
            res[key], py = compare(R, key, forms, sym)
        try:
            res[f'plink_{name}_equate'] = compare_equate(R, f'plink_{name}_equate', forms, compare(R, f'plink_{name}', forms)[1]['stocking-lord'])
        except Exception as e:
            res[f'plink_{name}_equate'] = dict(status='ERROR', error=repr(e))
    dx, gx = dich('3PL', 'D:'), poly('GPCM', 'G:')
    mixed = {f: dx[f] + gx[f] for f in ('X', 'Y')}
    res['plink_mixed'], pym = compare(R, 'plink_mixed', mixed)
    res['plink_mixed_equate'] = compare_equate({'m': dict(tse=R['plink_mixed']['tse'], ose=R['plink_mixed']['ose'])}, 'm', mixed, pym['stocking-lord'])
    if 'plink_dich_1PL_equate_MM' in R:
        res['plink_dich_1PL_equate_MM'] = rasch_equate(R, 'plink_dich_1PL_equate_MM', dich('1PL'))
        res['plink_poly_PCM_equate_MM'] = rasch_equate(R, 'plink_poly_PCM_equate_MM', poly('PCM'))
    print(json.dumps(res, indent=1, default=float))
