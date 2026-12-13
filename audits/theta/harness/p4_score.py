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
pats=np.array(list(itertools.product([0,1],repeat=6)),float)
for nm,c in [("2PL",np.zeros(6)),("3PL",C3)]:
    for meth,prior in [("ML",False),("MAP",True)]:
        th,se=T.score(pats,A,B,c,np.ones(6),method=meth); ref=np.array([mode(x,A,B,c,prior) for x in pats])
        ok=np.isfinite(ref)&np.isfinite(th); bad=np.isfinite(th)&~np.isfinite(ref)
        print(f"{nm} {meth}: max|theta-oracle|={np.abs(th[ok]-ref[ok]).max():.1e} over {ok.sum()} patterns; finite estimate where no interior maximum exists: {bad.sum()} (values {np.unique(np.round(th[bad],3))})")
    th,se=T.score(pats,A,B,c,np.ones(6),method="EAP")
    def eap(x):
        f=lambda t: mp.e**(logL(t,x,A,B,c,True)); Z=mp.quad(f,[-mp.inf,0,mp.inf]); m1=mp.quad(lambda t:t*f(t),[-mp.inf,0,mp.inf])/Z
        return float(m1),float(mp.sqrt(mp.quad(lambda t:(t-m1)**2*f(t),[-mp.inf,0,mp.inf])/Z))
    E=np.array([eap(x) for x in pats]); print(f"{nm} EAP (61-pt GH) vs exact integral: max|mean| {np.abs(th-E[:,0]).max():.1e} max|sd| {np.abs(se-E[:,1]).max():.1e}")
# exact counterexample: 2 items, common a=1.7, c=.25, b=(-1,1): e^{a(b2-b1)}=30 >= (1-c)/c=3 => MLE does not exist
a2,b2,c2=np.array([1.7,1.7]),np.array([-1.,1.]),np.array([.25,.25])
th,se=T.score(np.array([[0.,1.]]),a2,b2,c2,np.ones(2),method="ML")
print("theorem pattern (0,1): theta ML =",th,"SE =",se," (exact: MLE does not exist; logL strictly decreasing)")
