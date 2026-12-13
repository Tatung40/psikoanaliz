import numpy as np
def exact_data(S, N, seed=7):
    # deterministic X with mean 0 and cov_N(X)=S exactly (not Monte Carlo: moments are exact)
    p=S.shape[0]; Z=np.random.default_rng(seed).standard_normal((N,p)); Z-=Z.mean(0)
    Q,_=np.linalg.qr(Z); Z=Q*np.sqrt(N)
    return Z@np.linalg.cholesky(S).T
L0=np.array([[.8,0],[.7,0],[.6,0],[0,.75],[0,.65],[0,.55]]); rho=.4
P0=np.array([[1,rho],[rho,1]])
Sig0=L0@P0@L0.T; Sig0+=np.diag(1-np.diag(Sig0))
S1=Sig0.copy(); S1[0,3]=S1[3,0]=S1[0,3]+.10; S1[2,5]=S1[5,2]=S1[2,5]-.05
D=np.diag([2,1,3,.5,1.5,1.]); S=D@S1@D; N=400
X=exact_data(S,N)
if __name__=="__main__":
    np.savetxt("X.csv",X,delimiter=",",header="V1,V2,V3,V4,V5,V6",comments="",fmt="%.17g")
    print(np.abs(np.cov(X.T,ddof=0)-S).max(), np.linalg.eigvalsh(S).min())
