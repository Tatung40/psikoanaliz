# Item-local population KL projections of the law-1 truth onto observed walls, and holdout noncentrality there.
import numpy as np,json
from scipy.optimize import minimize
from geo import *
K=4;n_pilot=400;n_hold=600
T=truth(K);P0=[law(T[g],g,K) for g in range(3)]
def kl(par):return sum(np.sum(P0[g]*np.log(P0[g]/law(par[g],g,K))) for g in range(3))
def chi2(par):return sum(np.sum(P0[g]**2/law(par[g],g,K))-1 for g in range(3))
def build(spec,x):
    par=[t.copy() for t in T]
    for (gs,j,k),v in zip(spec,x):
        for g in gs:par[g][j][k]=v
    return par
cases={ # wall: fixed coordinate; free: item-local coordinates re-optimised (others at truth)
 'M1 a=5':   ([((0,1,2),0,0)],[5],[((0,1,2),0,1),((0,1,2),0,2),((0,1,2),0,3)]),
 'M1 g=.5':  ([((0,1,2),0,2)],[.5],[((0,1,2),0,0),((0,1,2),0,1),((0,1,2),0,3)]),
 'M11 u=.5': ([((0,1,2),10,3)],[.5],[((0,1,2),10,0),((0,1,2),10,1),((0,1,2),10,2)]),
 'M4 a=5':   ([((0,1,2),3,0)],[5],[((0,1,2),3,1),((0,1,2),3,2),((0,1,2),3,3)]),
 'M9 a=5':   ([((0,1,2),8,0)],[5],[((0,1,2),8,1),((0,1,2),8,2),((0,1,2),8,3)]),
 'M8 a=5':   ([((0,1,2),7,0)],[5],[((0,1,2),7,1),((0,1,2),7,2),((0,1,2),7,3)]),
 'F2 M7 a=5':([((2,),6,0)],[5],[((2,),6,1),((0,1,2),6,2),((0,1,2),6,3)]),
}
def holdout(par):
    co,out=jac(par,K,'H1');F=sum((M/P)@M.T for P,M in out)/3
    W=np.linalg.solve(F[4:,4:],F[4:,:4])                      # pilot-model projection (as registered: F at pilot point)
    beta=np.zeros(4);S=np.zeros((4,4))
    for g,(P,M) in enumerate(out):
        psi=(M[:4]-W.T@M[4:])/P;m=psi@P0[g];beta+=m/3;S+=((psi*P0[g])@psi.T-np.outer(m,m))/3
    return n_hold*3*beta@np.linalg.solve(S,beta)
res={}
for name,(fix,val,free) in cases.items():
    x0=[T[s[0][0]][s[1]][s[2]] for s in free];bnd=[BOX['abgu'[s[2]]] for s in free]
    f=lambda x:kl(build(fix+free,list(val)+list(x)))
    best=None
    for start in (x0,):
        r=minimize(f,np.clip(x0,[b[0]+1e-3 for b in bnd],[b[1]-1e-3 for b in bnd]),method='L-BFGS-B',bounds=bnd,options=dict(maxiter=500,ftol=1e-15,gtol=1e-12))
        best=r if best is None or r.fun<best.fun else best
    par=build(fix+free,list(val)+list(best.x))
    # feasibility of the wall point in the registered box (u>g, box)
    lam=holdout(par);k=n_pilot*best.fun
    res[name]=dict(point=[round(v,6) for v in best.x],pilotKL=k,BH_err=.5*np.exp(-k),pilot_chi2=n_pilot*chi2(par),lam=lam)
    print(f'{name:10s} free={np.round(best.x,4)}  n*KL={k:.4f}  BH lower bound={.5*np.exp(-k):.3f}  holdout lambda={lam:.4f}')
print('truth holdout lambda (sanity, must be 0):',holdout(T))
json.dump(res,open('kl.json','w'),indent=1)
