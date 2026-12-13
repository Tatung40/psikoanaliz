import numpy as np, mpmath as mp
from scipy.optimize import minimize
# theta = (free loadings by column, psi (p), rho (m(m-1)/2));  Phi has unit diagonal (std.lv)
def unpack(t,mask):
    p,m=mask.shape; L=np.zeros((p,m)); k=mask.sum(); L[mask.T.astype(bool).T]=0
    L.T[mask.T==1]=t[:k]; psi=t[k:k+p]; P=np.eye(m); il=np.tril_indices(m,-1); P[il]=t[k+p:]; P.T[il]=t[k+p:]
    return L,psi,P
def sigma(t,mask): L,psi,P=unpack(t,mask); return L@P@L.T+np.diag(psi)
def dsig(t,mask):  # analytic dSigma/dtheta_a, list of p x p
    L,psi,P=unpack(t,mask); p,m=mask.shape; out=[]
    LP=L@P
    for j in range(m):
        for i in range(p):
            if mask[i,j]: E=np.zeros((p,p)); E[i,:]+=LP[:,j]; E[:,i]+=LP[:,j]; out.append(E)
    for i in range(p): E=np.zeros((p,p)); E[i,i]=1; out.append(E)
    for (j,k) in zip(*np.tril_indices(m,-1)): out.append(np.outer(L[:,j],L[:,k])+np.outer(L[:,k],L[:,j]))
    return out
def F(t,S,mask):
    Sg=sigma(t,mask); s,ld=np.linalg.slogdet(Sg)
    return np.inf if s<=0 else ld+np.trace(S@np.linalg.inv(Sg))
def grad(t,S,mask):
    Sg=sigma(t,mask); Si=np.linalg.inv(Sg); W=Si-Si@S@Si; return np.array([np.sum(W*Da) for Da in dsig(t,mask)])
def fit(S,mask,t0=None):
    p,m=mask.shape; k=mask.sum()
    if t0 is None: t0=np.r_[np.sqrt(np.diag(S))[np.nonzero(mask)[0]]*.7, np.diag(S)*.5, np.zeros(m*(m-1)//2)]
    r=minimize(F,t0,args=(S,mask),jac=grad,method="BFGS",options=dict(gtol=1e-12,maxiter=10000))
    t=r.x
    for _ in range(20):  # Fisher scoring polish
        I=expinfo(t,mask); t=t-np.linalg.solve(2*I,grad(t,S,mask))
    return t
def expinfo(t,mask):  # per-observation expected Fisher information: 1/2 tr(Si Sa Si Sb)
    Si=np.linalg.inv(sigma(t,mask)); Ds=[Si@D for D in dsig(t,mask)]
    return np.array([[.5*np.sum(A*B.T) for B in Ds] for A in Ds])
def loglik(t,S,N,mask):
    p=S.shape[0]; Sg=sigma(t,mask); return -N/2*(p*np.log(2*np.pi)+np.linalg.slogdet(Sg)[1]+np.trace(S@np.linalg.inv(Sg)))
mp.mp.dps=40
def obsinfo_mp(t,S,mask,h=mp.mpf('1e-12')):
    # high-precision central second differences of f = 1/2[log|Sigma| + tr(S Sigma^-1)] (per-observation -loglik, up to const)
    Sm=mp.matrix(S.tolist())
    def f(tt):
        L,psi,P=unpack(np.array([float(x) for x in tt]),mask)  # structure only
        p,m=mask.shape; Lm=mp.matrix(p,m); k=0
        for j in range(m):
            for i in range(p):
                if mask[i,j]: Lm[i,j]=tt[k]; k+=1
        Pm=mp.eye(m); kk=k+p
        for (a,b) in zip(*np.tril_indices(m,-1)): Pm[a,b]=Pm[b,a]=tt[kk]; kk+=1
        Sg=Lm*Pm*Lm.T
        for i in range(p): Sg[i,i]+=tt[k+i]
        return (mp.log(mp.det(Sg))+sum((Sm*mp.inverse(Sg))[i,i] for i in range(p)))/2
    t=[mp.mpf(x) for x in t]; n=len(t); H=mp.matrix(n,n)
    for a in range(n):
        for b in range(a,n):
            def fe(sa,sb):
                u=list(t); u[a]+=sa*h; u[b]+=sb*h; return f(u)
            H[a,b]=H[b,a]=(fe(1,1)-fe(1,-1)-fe(-1,1)+fe(-1,-1))/(4*h*h)
    return np.array(H.tolist(),dtype=float)
