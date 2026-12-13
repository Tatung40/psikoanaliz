import numpy as np, pandas as pd, mpmath as mp, warnings, jax, jax.numpy as jnp; warnings.simplefilter("ignore")
import theta as T; from theta import info as TI, models as TM
mp.mp.dps=50
X=np.loadtxt("X2pl.csv",delimiter=",",skiprows=1); pats,cnt=np.unique(X,axis=0,return_counts=True)
m=T.fit(X,"2PL"); r=m._r; nodes=np.asarray(r.nodes); w=np.asarray(r.weights)
def oracle(a,b):   # 50-digit Fisher (gradient) and Louis (Hessian) identities on the same quadrature
    J=len(a); q=2*J; ll=mp.mpf(0); g=mp.matrix(q,1); H=mp.matrix(q,q)
    th=[mp.mpf(x) for x in nodes]; W=[mp.mpf(x) for x in w]; A=[mp.mpf(x) for x in a]; Bb=[mp.mpf(x) for x in b]
    sig=[[1/(1+mp.e**(-A[j]*(t-Bb[j]))) for t in th] for j in range(J)]
    for pat,n in zip(pats,cnt):
        n=int(n)
        lp=[]; S=[]; D2=[]
        for k,t in enumerate(th):
            l=mp.log(W[k]); s=mp.matrix(q,1); h=mp.matrix(q,q)
            for j in range(J):
                p=sig[j][k]; x=int(pat[j]); l+=mp.log(p) if x else mp.log(1-p); rr=x-p; v=p*(1-p); da=t-Bb[j]; db=-A[j]
                s[j]=rr*da; s[J+j]=rr*db; h[j,j]=-v*da*da; h[J+j,J+j]=-v*db*db; h[j,J+j]=h[J+j,j]=-v*da*db-rr
            lp.append(l); S.append(s); D2.append(h)
        M=max(lp); Z=sum(mp.e**(l-M) for l in lp); post=[mp.e**(l-M)/Z for l in lp]; ll+=n*(M+mp.log(Z))
        Es=sum((post[k]*S[k] for k in range(len(th))),mp.matrix(q,1)); g+=n*Es
        H+=n*(sum((post[k]*(D2[k]+S[k]*S[k].T) for k in range(len(th))),mp.matrix(q,q))-Es*Es.T)
    return float(ll),np.array(g.tolist(),float).ravel(),np.array(H.tolist(),float)
import pickle
ll,g,H=oracle(m.a,m.b)
Xm=jnp.asarray(X); Om=jnp.asarray(1-X); vec=jnp.r_[jnp.asarray(m.a),jnp.asarray(m.b)]
f=lambda v: TI._neg_marginal_ll(v,Xm,Om,r.nodes,jnp.log(r.weights),r.spec,6)
gj=-np.asarray(jax.grad(f)(vec)); Hj=-np.asarray(jax.hessian(f)(vec))
print("loglik: theta %.12f oracle %.12f  diff %.1e"%(m.loglik,ll,m.loglik-ll))
print("JAX vs 50-digit Fisher identity: max|dgrad|=%.1e (|grad|=%.1e); Louis Hessian max rel err=%.1e"%(np.abs(gj-g).max(),np.abs(g).max(),np.abs(Hj-H).max()/np.abs(H).max()))
mr=pd.read_csv("mirt_2PL.csv"); mr.columns=["a","b","g","u","sa","sb","sg","su"]; se=m.standard_errors(X)
print("2PL vs mirt(TOL 1e-10): max|a|=%.1e max|b|=%.1e dlogL=%.2e (mirt -6961.485)"%(np.abs(m.a-mr.a).max(),np.abs(m.b-mr.b).max(),m.loglik+6961.485))
print("   SE vs mirt Oakes: max rel a %.1e  b %.1e ; theta max |est-mirt|/SE = %.3f"%(np.abs(se['a']/mr.sa-1).max(),np.abs(se['b']/mr.sb-1).max(),max(np.abs(m.a-mr.a).max()/se['a'].min(),np.abs(m.b-mr.b).max()/se['b'].min())))
# refit to tight tolerance: is the discrepancy EM stopping error?
mt=T.fit(X,"2PL",tol=1e-10,max_iter=20000); print("   theta tol=1e-10: it %d max|a|=%.1e max|b|=%.1e vs mirt"%(mt.n_iter,np.abs(mt.a-mr.a).max(),np.abs(mt.b-mr.b).max()))
m1=T.fit(X,"1PL",tol=1e-10,max_iter=20000); R=pd.read_csv("mirt_Rasch.csv")
print("1PL shared-a vs mirt Rasch (a=sd(theta)=1.099668, b=d-form/sd): a=%.6f  max|b - b_R/sd|=%.1e  dlogL=%.1e"%(m1.a[0],np.abs(m1.b-R.b/1.099668).max(),m1.loglik+6998.77))
