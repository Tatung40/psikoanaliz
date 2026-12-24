import numpy as np
from geo import *
exec(open('tv.py').read().split("T=truth(K);psi")[0])
T=truth(K);co,out=jac(T,K,'H1');F=sum((M/P)@M.T for P,M in out)/3;Wm=np.linalg.solve(F[4:,4:],F[4:,:4])
psi=[(M[:4]-Wm.T@M[4:])/P for P,M in out];J=sum((p*P)@p.T for p,(P,M) in zip(psi,out))/3
E,V=np.linalg.eigh(J);Jm=V@np.diag(E**-.5)@V.T;pw=[Jm@p for p in psi]
th=np.concatenate([MU[g]+SD[g]*z for g in range(3)]);o=np.argsort(th,kind='stable');b=1800
def kern(gi,j,vals):           # vals: (C,4096) functions of the pattern; returns (C,nodes) single-item kernel incl. weights/3
    thg=MU[gi]+SD[gi]*z;f=[]
    for i in range(12):
        a,bb,g,u=T[gi][i];L=1/(1+np.exp(-a*(thg-bb)));Pi=g+(u-g)*L;f.append((1-Pi,Pi))
    def tab(js):
        Tb=np.ones((1,len(z)))
        for i in js:
            f0,f1=(-np.ones_like(z),np.ones_like(z)) if i==j else f[i]
            Tb=np.vstack([Tb*f0,Tb*f1])
        return Tb
    H1,H2=tab(range(6)),tab(range(6,12));ps=vals.reshape(-1,64,64)
    return np.stack([np.sum((H1.T@ps[c])*H2.T,axis=1) for c in range(len(ps))])*w/3
anch=[0,1,3,4,5,7,8,9,10,11];res=[]
for j in anch:
    G=np.hstack([kern(g,j,pw[g]) for g in range(3)])[:,o];Gam=np.cumsum(G,axis=1)
    s=np.linalg.norm(Gam,axis=0).max()+np.linalg.norm(G,axis=0).max()      # continuum sup <= grid sup + one node
    # covariance under the true null law: Sigma0-J = sum_x psi psi'(p0-q) - beta beta'; kernel of psi psi' (no orthogonality)
    G2=np.hstack([kern(g,j,np.einsum('ax,bx->abx',pw[g],pw[g]).reshape(16,-1)) for g in range(3)])[:,o]
    Gam2=np.cumsum(G2,axis=1)
    op=lambda v:np.linalg.norm(v.reshape(4,4),2)
    eta=.5*op(Gam2[:,-1])+2*max(op(Gam2[:,k]) for k in range(Gam2.shape[1]))+max(op(G2[:,k]) for k in range(G2.shape[1]))
    lq=b*(2*s)**2;eta2=eta+(2*s)**2                                       # beta beta' term
    res.append((f'M{j+1}',lq,eta2,lq/(1-eta2) if eta2<1 else np.inf))
for r in res:print('%s lambda_q<=%.3f eta<=%.3f lambda_0<=%.3f'%r)
