import numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
import theta as T
X=np.loadtxt("X3pl.csv",delimiter=",",skiprows=1); pats,cnt=np.unique(X,axis=0,return_counts=True)
x,w=np.polynomial.hermite.hermgauss(61); th=np.sqrt(2)*x; w=w/np.sqrt(np.pi)
def ll(a,b,c):
    P=c[:,None]+(1-c)[:,None]/(1+np.exp(-a[:,None]*(th[None]-b[:,None]))); L=np.exp(pats@np.log(P)+(1-pats)@np.log1p(-P))@w; return cnt@np.log(L)
lb=lambda c,p,q: np.sum((p-1)*np.log(c)+(q-1)*np.log1p(-c))
m=T.fit(X,"3PL",tol=1e-9,max_iter=100000); mr=pd.read_csv("mirt_3PL_prior.csv"); mr.columns=["a","b","g","u","sa","sb","sg","su"]
for nm,(a,b,c) in [("theta",(m.a,m.b,m.c)),("mirt",(mr.a.values,mr.b.values,mr.g.values))]:
    print(f"{nm:6} loglik {ll(a,b,c):.4f}  obj Beta(2,8) in c {ll(a,b,c)+lb(c,2,8):.4f}  obj Beta(3,9) (=Beta(2,8) on logit scale w/ Jacobian) {ll(a,b,c)+lb(c,3,9):.4f}")
m39=T.fit(X,"3PL",tol=1e-9,max_iter=100000,priors=T.Priors(c_a=3.0,c_b=9.0)); print("theta with Beta(3,9): max|a-mirt| %.4f |b| %.4f |c| %.4f"%(np.abs(m39.a-mr.a).max(),np.abs(m39.b-mr.b).max(),np.abs(m39.c-mr.g).max()))
