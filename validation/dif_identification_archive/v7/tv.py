import numpy as np,json
from scipy.stats import chi2,ncx2
from geo import *
import cert
K=4;b=1800;A=1200
def kernels(par):
    co,out=jac(par,K,'H1');F=sum((M/P)@M.T for P,M in out)/3;W=np.linalg.solve(F[4:,4:],F[4:,:4])
    psi=[(M[:4]-W.T@M[4:])/P for P,M in out];J=sum((p*P)@p.T for p,(P,M) in zip(psi,out))/3
    E,V=np.linalg.eigh(J);Jm=V@np.diag(E**-.5)@V.T;G1={};G2={};G0={}
    for gi,(P,M) in enumerate(out):
        th=MU[gi]+SD[gi]*z;f=[]
        for j in range(12):
            a,bb,g,u=par[gi][j];L=1/(1+np.exp(-a*(th-bb)));Pj=g+(u-g)*L;f.append((1-Pj,Pj))
        ps=(Jm@psi[gi]).reshape(4,64,64)
        def tab(js,sub):
            T=np.ones((1,len(z)))
            for i in js:
                f0,f1=(-np.ones_like(z),np.ones_like(z)) if i in sub else f[i]
                T=np.vstack([T*f0,T*f1])
            return T
        def kern(sub):
            H1,H2=tab(range(6),sub),tab(range(6,12),sub)
            return np.stack([np.sum((H1.T@ps[c])*H2.T,axis=1) for c in range(4)])*w/3
        G0[gi]=kern(())
        for j in range(12):
            G1[(gi,j)]=kern((j,))
            for jj in range(j+1,12):G2[(gi,j,jj)]=kern((j,jj))
    return psi,out,G0,G1,G2
T=truth(K);psi,out,G0,G1,G2=kernels(T)
anch=[0,1,3,4,5,7,8,9,10,11]
# single-item TV certificate: integral G_j = 0 by g/u orthogonality (F+L=1) => beta_j = -int Gamma_j dDelta_j, TV(Delta_j)<=2 for ANY monotone [0,1] true IRF
sup1={};lam1={}
for j in anch:
    G=sum(G1[(g,j)] for g in range(3));Gam=np.cumsum(G,axis=1)
    assert np.abs(G.sum(axis=1)).max()<1e-12
    sup1[j]=np.linalg.norm(Gam,axis=0).max();lam1[j]=b*(2*sup1[j])**2
print('single-anchor TV certificate (any monotone true IRF), lambda<=',{f'M{j+1}':round(lam1[j],3) for j in anch})
print('all ten anchors, first-order terms only: lambda<=%.2f'%(b*(2*sum(sup1.values()))**2))
# pair terms: |int G_jk D_j D_k| <= |Gamma_jk(inf)|*|D_j D_k(inf)| + sup|Gamma_jk|*TV(D_j D_k); data-free |D(inf)|<=.5 (u in [.5,1]), TV(D_jD_k)<=4
tot2=0;mx=0
for j in anch:
    for k in anch:
        if k<=j:continue
        G=sum(G2[(g,j,k)] for g in range(3));Gam=np.cumsum(G,axis=1)
        t=np.linalg.norm(Gam[:,-1])*.25+4*np.linalg.norm(Gam,axis=0).max();tot2+=t;mx=max(mx,t)
print('pair-interaction TV bound: max single pair lambda<=%.3f; all 45 anchor pairs lambda<=%.1f'%(b*mx**2,b*tot2**2))
# witnesses (single evaluations, q = law-1 point): exact lambda
def lam(t):
    P0=[law(t[g],g,K) for g in range(3)];beta=sum(p@P0[g] for g,p in enumerate(psi))/3
    S0=sum(((p*P0[g])@p.T-np.outer(p@P0[g],p@P0[g])) for g,p in enumerate(psi))/3
    J=sum((p*out[g][0])@p.T for g,p in enumerate(psi))/3;E,V=np.linalg.eigh(J);Jm=V@np.diag(E**-.5)@V.T
    kl=600*sum(np.sum(P0[g]*np.log(P0[g]/out[g][0])) for g in range(3))
    return kl,b*beta@np.linalg.solve(S0,beta),np.linalg.norm(Jm@S0@Jm-np.eye(4),2)
W={}
t=[x.copy() for x in T]
for g in range(3):
    for j in anch:t[g][j]=[5,T[g][j][1],0,1]
W['all ten anchors -> near-steps']=t
t=[x.copy() for x in T]
for g in range(3):t[g][0]=[5,-.5442,.4322,.8204];t[g][10]=[4.8784,.663,.1398,.5]
W['M1 a=5 + M11 u=.5 ridge points']=t
t=[x.copy() for x in T];t[2][2]=[2.5,-.4,0,1];t[1][2]=[2.5,-.4,0,1];t[0][2]=[2.5,-.4,0,1]
W['M3 common curve a=1.1->2.5']=t
for nm,t in W.items():
    kl,l,c=lam(t);print(f'witness {nm}: holdout n*KL={kl:.1f} exact lambda={l:.3g} ||J^-1/2 Sigma0 J^-1/2 - I||={c:.3f} size={ncx2.sf(chi2.ppf(.95,4),4,max(l,1e-12)):.3f}')
