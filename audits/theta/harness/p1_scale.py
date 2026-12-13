import numpy as np, warnings, inspect; warnings.simplefilter("ignore")
import theta as T; from fx import *
print("fit signature:",str(inspect.signature(T.fit))[:200])
X=expected_data(A,B,N=2000)
m0=T.fit(X,"2PL"); s,t=10.0,50.0; m1=T.fit(X,"2PL",prior_mean=t,prior_sd=s)
print("calib: max|a1-a0/s|=%.2e max|b1-(s b0+t)|=%.2e dlogL=%.2e  it %d/%d conv %s/%s"%(np.abs(m1.a-m0.a/s).max(),np.abs(m1.b-(s*m0.b+t)).max(),m1.loglik-m0.loglik,m0.n_iter,m1.n_iter,m0.converged,m1.converged))
pats=np.array([[1,1,1,0,0,0],[1,1,1,1,1,0],[0,1,0,1,0,0]],float)
for meth in ["ML","MAP","EAP"]:
    th0,se0=T.score(pats,m0.a,m0.b,m0.c,m0.d,method=meth)
    th1,se1=T.score(pats,m1.a,m1.b,m1.c,m1.d,method=meth,prior_mean=t,prior_sd=s)
    th2,se2=m1.score(pats,method=meth)            # model method, as a user would call it
    print(f"{meth}: std {np.round(th0,4)} | T-metric explicit prior {np.round(th1,4)} (expected {np.round(s*th0+t,4)}) | model.score {np.round(th2,4)} | SE ratio {np.round(se1/se0,3)}")
