"""Case 152. Independent balanced crossed REML via tensor contrasts, on raw variance scale."""
import itertools
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from validation.gtheory_rebuild.cases import layout, simulate
from core import gtheory


def audit(d, fits):
    dims = "piro"
    y = d.sort_values([*dims, 'k']).score.to_numpy().reshape(8, 3, 3, 2, 2)
    n = y.size
    terms = [frozenset(s) for j in range(1,5) for s in itertools.combinations(dims,j)]
    # Project on a contrast for each selected axis and on constants for the rest.
    def energy(term):
        z = y.mean(axis=4)
        for j, name in enumerate(dims):
            avg = z.mean(axis=j, keepdims=True)
            z = z-avg if name in term else avg
        return float((z*z).sum() * n/z.size)
    counts = dict(zip(dims, y.shape))
    ss = np.array([energy(t) for t in terms] + [np.sum((y-y.mean(axis=4,keepdims=True))**2)])
    df = np.array([np.prod([counts[k]-1 for k in t]) for t in terms] + [n//2])
    L = np.ones((16,16))
    L[:-1,:-1] = [[n/np.prod([counts[k] for k in t]) if a<=t else 0 for t in terms] for a in terms]
    L[-1,:-1] = 0
    assert np.linalg.matrix_rank(L)==16 and df.sum()==n-1
    np.testing.assert_allclose(sum(ss),y.var()*n,rtol=1e-13)
    def objective(v):
        x = L@v
        return .5*(np.log(n)+sum(df*np.log(2*np.pi*x)+ss/x)), .5*L.T@((df-ss/x)/x)
    def curvature(v):
        x = L@v
        return (L.T*((ss/x-.5*df)/x**2))@L
    opt = minimize(objective, np.ones(16), jac=True, bounds=[(0,None)]*16,method='SLSQP',
                   options={'ftol':1e-12,'maxiter':500})
    assert opt.success
    free = opt.x>1e-9
    best = opt.x.copy()
    best[~free] = 0
    for _ in range(2):
        best[free] -= np.linalg.solve(curvature(best)[np.ix_(free,free)],objective(best)[1][free])
    assert min(best[free])>0 and min(objective(best)[1][~free])>0
    def stats(v):
        val,g = objective(v)
        h = curvature(v)[np.ix_(free,free)]
        return dict(o=v[3], logLik=-val, loss=val-objective(best)[0],
                    face_score=max(abs(g[free])), active_scores=(-g[~free]).tolist(),
                    min_curvature=np.linalg.eigvalsh(h)[0], condition=np.linalg.cond(h),
                    max_scaled=max(abs(v-best))/best.sum())
    out = dict(spectral=stats(best))
    assert out['spectral']['min_curvature']>0 and out['spectral']['face_score']<1e-9
    def vector(series):
        m = {frozenset(k.split(':')):v for k,v in series.items()}
        return np.array([m[t] for t in terms]+[series['Residual']])
    for (alg,start),part in fits.groupby(['optimizer','start']):
        v = vector(part.set_index('term').variance)
        out[f'{alg}_{start}'] = stats(v)
        assert abs(objective(v)[0]+part.loglik.iloc[0])<1e-8
    e = gtheory.analyze(d,'p x i x r x o',{k:k for k in dims},'score',estimators=('REML',),replicated=True)['estimates']['REML']
    v = vector(e['table'].raw.rename(index={'residual':'Residual'}))
    out['application'] = stats(v)
    assert out['application']['max_scaled']<=1e-4 and abs(objective(v)[0]+e['diagnostics']['loglik'])<1e-8
    out['zero'] = [':'.join(sorted(t)) for t,ok in zip(terms,free) if not ok]
    return out


if __name__ == '__main__':
    design = 'p x i x r x o'
    data = simulate(design,layout(design,2),17011,{'p':3.})
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        data.drop(columns='k').to_csv(root/'input.csv',index=False)
        subprocess.run(['Rscript','--vanilla',Path(__file__).with_name('starts.R'),root/'input.csv',root/'fits.csv'],check=True)
        print(json.dumps(audit(data,pd.read_csv(root/'fits.csv')),indent=2))
