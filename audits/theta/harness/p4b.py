import numpy as np, mpmath as mp, itertools, warnings; warnings.simplefilter("ignore")
import theta as T; from fx import A,B,C3; from oracle_score import logL, mode
pats=np.array(list(itertools.product([0,1],repeat=6)),float)
th,_=T.score(pats,A,B,C3,np.ones(6),method="ML")
for i,x in enumerate(pats):
    ref=mode(x,A,B,C3,False); t=mp.mpf(th[i])
    if not np.isfinite(th[i]) or (np.isfinite(ref) and abs(th[i]-ref)<1e-6): continue
    f=lambda s: logL(s,x,A,B,C3,False); g=float(mp.diff(f,t)); h=float(mp.diff(f,t,2))
    print(f"pattern {x.astype(int)} theta={th[i]:+.4f} oracle(global)={ref:+.4f} | dlogL/dtheta={g:+.2e} d2={h:+.2e} -> {'local max (stationary)' if abs(g)<1e-6 and h<0 else 'NOT stationary'}; logL theta {float(f(t)):.4f} vs global {float(f(mp.mpf(ref))) if np.isfinite(ref) else float('nan'):.4f}")
