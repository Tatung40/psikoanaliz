# Exact single-item bias kernel G_j (multilinearity) and pilot-computable noncentrality bounds. Deterministic.
import numpy as np,json
from geo import *
K=4;b=1800
def setup(par):
    co,out=jac(par,K,'H1');F=sum((M/P)@M.T for P,M in out)/3;W=np.linalg.solve(F[4:,4:],F[4:,:4])
    psi=[(M[:4]-W.T@M[4:])/P for P,M in out];S=sum((p*P)@p.T for p,(P,M) in zip(psi,out))/3   # J under q
    return out,psi,S
def kernels(par,psi,S):
    # G_j^g(theta_k): sum_x psi_g(x) (2x_j-1) prod_{i!=j} f_i(x_i|theta_k) phi_g(theta_k) w_k ; whitened by S^{-1/2}
    E,V=np.linalg.eigh(S);Wh=V@np.diag(E**-.5)@V.T;G={}
    for gi in range(3):
        th=MU[gi]+SD[gi]*z;f=[]
        for j in range(12):
            a,bb,g,u=par[gi][j];L=1/(1+np.exp(-a*(th-bb)));P=g+(u-g)*L;f.append((1-P,P))
        for j in range(12):
            def half(js):
                T=np.ones((1,len(z)))
                for i in js:
                    f0,f1=(-np.ones_like(z),np.ones_like(z)) if i==j else f[i]
                    T=np.vstack([T*f0,T*f1])
                return T
            H1,H2=half(range(6)),half(range(6,12))
            ps=(Wh@psi[gi]).reshape(4,64,64)                   # patterns: first half index major
            Gk=np.einsum('cpq,pk,qk->ck',ps,H1,H2)*w/3         # per-node contributions (weights incl. 1/3 group share)
            G[(gi,j)]=Gk
    return G
for tag,par in [('truth',truth(K))]+[(n,None) for n in ('M11 u=.5','M1 a=5')]:
    if par is None:
        d=json.load(open('kl.json'))[tag]['point'];par=[t.copy() for t in truth(K)]
        j,kfix,vfix,free={'M11 u=.5':(10,3,.5,(0,1,2)),'M1 a=5':(0,0,5,(1,2,3))}[tag]
        for g in range(3):
            par[g][j][kfix]=vfix
            for k,v in zip(free,d):par[g][j][k]=v
    out,psi,S=setup(par);G=kernels(par,psi,S)
    # single-item bound: ||beta_white|| <= sum_j ||Delta_j||_inf * int ||G_j(theta)||_2 ; anchors common across groups
    anchors=[0,1,3,4,5,7,8,9,10,11]
    nrm={j:np.sum(np.linalg.norm(sum(G[(g,j)] for g in range(3)),axis=0)) for j in range(12) if j!=6}
    nrm7=sum(np.sum(np.linalg.norm(G[(g,6)],axis=0)) for g in range(3))
    tot=sum(nrm[j] for j in anchors)
    print(f'[{tag}] per-anchor L1 kernel norms:',' '.join(f'M{j+1}:{nrm[j]:.2e}' for j in anchors))
    print(f'   M3(common):{nrm[2]:.2e} M7(group-specific, summed):{nrm7:.2e}')
    print(f'   bound on holdout lambda for arbitrary single-anchor IRF misfit |Delta|<=1: {b*max(nrm[j] for j in anchors)**2:.3e};'
          f' all ten anchors simultaneously, first-order terms only: {b*tot**2:.3e}')
# positive control: truth with real DIF (registered law 3: F2 M3 b+.6) vs null pilot point
T=truth(K);out,psi,S=setup(T);P3=[law(T[0],0,K),law(T[1],1,K)];t3=T[2].copy();t3[2][1]+=.6;P3.append(law(t3,2,K))
beta=sum(p@P3[g] for g,p in enumerate(psi))/3;print('positive control (law-3 DIF, truth pilot): lambda=%.2f'%(b*beta@np.linalg.solve(S,beta)))
