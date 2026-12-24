# Canonical correlation c between whitened psi and nonparametric anchor tangent spaces R_j = {(2x_j-1) int prod_{i!=j} f_i h phi / q}.
import numpy as np
from geo import *
K=4;T=truth(K);co,out=jac(T,K,'H1');F=sum((M/P)@M.T for P,M in out)/3;W=np.linalg.solve(F[4:,4:],F[4:,:4])
psi=[(M[:4]-W.T@M[4:])/P for P,M in out];J=sum((p*P)@p.T for p,(P,M) in zip(psi,out))/3
E,V=np.linalg.eigh(J);Jm=V@np.diag(E**-.5)@V.T
Psi=np.vstack([(np.sqrt(P/3)*(Jm@p)).T for p,(P,M) in zip(psi,out)])          # 12288 x 4, orthonormal columns
knots=np.arange(-10,10.001,.1)                                               # common theta hat basis, h common across groups
def Aj(j):
    blocks=[]
    for gi,(P,M) in enumerate(out):
        th=MU[gi]+SD[gi]*z;f=[]
        for i in range(12):
            a,bb,g,u=T[gi][i];L=1/(1+np.exp(-a*(th-bb)));Pi=g+(u-g)*L;f.append((1-Pi,Pi))
        hat=np.maximum(0,1-np.abs(th[None,:]-knots[:,None])/.1)              # 201 x nodes
        def tab(js):
            Tb=np.ones((1,len(z)))
            for i in js:
                f0,f1=(-np.ones_like(z),np.ones_like(z)) if i==j else f[i]
                Tb=np.vstack([Tb*f0,Tb*f1])
            return Tb
        H1,H2=tab(range(6)),tab(range(6,12))
        X=np.einsum('pk,qk,mk->pqm',H1,H2,hat*w).reshape(4096,-1)          # cells x basis
        blocks.append(X/np.sqrt(3*P)[:,None])
    return np.vstack(blocks)
def corr(A,tol=1e-9):
    U,s,_=np.linalg.svd(A,full_matrices=False);r=(s>tol*s[0]).sum();Q=U[:,:r]
    return np.linalg.norm(Psi.T@Q,2),r
anch=[0,1,3,4,5,7,8,9,10,11];As={j:Aj(j) for j in anch}
for j in anch:
    c,r=corr(As[j]);print(f'M{j+1}: c_j={c:.4f} (numerical rank {r})',end='; ')
c,r=corr(np.hstack([As[j] for j in anch]));print(f'\nall ten anchors jointly: c={c:.4f} (rank {r})')
for tol in (1e-6,1e-12):print(f'  cutoff {tol:g}: c_all={corr(np.hstack([As[j] for j in anch]),tol)[0]:.4f}')
