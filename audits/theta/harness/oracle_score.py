import numpy as np, mpmath as mp, itertools, warnings; warnings.simplefilter("ignore")
import theta as T; from fx import A,B,C3
mp.mp.dps=40
def logL(t,x,a,b,c,prior):   # exact log-likelihood (+ log N(0,1) density for MAP), mpmath
    s=mp.mpf(0)
    for xj,aj,bj,cj in zip(x,a,b,c):
        p=mp.mpf(cj)+(1-mp.mpf(cj))/(1+mp.e**(-mp.mpf(aj)*(t-mp.mpf(bj)))); s+=mp.log(p) if xj else mp.log(1-p)
    return s-(t*t/2 if prior else 0)
def mode(x,a,b,c,prior):
    g=np.linspace(-12,12,4801); v=[float(logL(mp.mpf(t),x,a,b,c,prior)) for t in g]; i=int(np.argmax(v))
    if i in (0,len(g)-1): return np.nan            # supremum at the grid edge: no interior mode
    return float(mp.findroot(lambda t: mp.diff(lambda s: logL(s,x,a,b,c,prior),t),g[i]))
