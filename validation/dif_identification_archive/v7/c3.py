import numpy as np,json
from scipy.optimize import minimize
import geo
from geo import *
d=json.load(open('kl.json'));print('4PL exact holdout lambda (b=1800) and C-S bound b*chi2:')
for k,v in d.items():print(f'  {k:10s} lambda={v["lam"]:.3e}  b*chi2={1800/400*v["pilot_chi2"]:.3f}')
K=3;T=truth(3);P0=[law(T[g],g,3) for g in range(3)]
def kl(par):return sum(np.sum(P0[g]*np.log(P0[g]/law(par[g],g,3))) for g in range(3))
for j,k,v in [(0,2,.5),(0,0,5),(1,2,.5),(11,2,.5),(3,0,5),(8,0,5),(7,0,5),(10,0,5)]:
    free=[i for i in range(3) if i!=k]
    def f(x):
        par=[t.copy() for t in T]
        for g in range(3):
            par[g][j][k]=v
            for i,xx in zip(free,x):par[g][j][i]=xx
        return kl(par)
    bnd=[BOX['abgu'[i]] for i in free];x0=np.clip([T[0][j][i] for i in free],[b[0]+1e-3 for b in bnd],[b[1]-1e-3 for b in bnd])
    r=minimize(f,x0,method='L-BFGS-B',bounds=bnd,options=dict(ftol=1e-15,gtol=1e-12,maxiter=500))
    print(f'3PL M{j+1} {"abg"[k]}={v}: n*KL={300*r.fun:.3f} at {np.round(r.x,4)}')
