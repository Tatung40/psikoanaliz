"""Deterministic expected-frequency fixtures: every response pattern appears round(N*P(pattern)) times."""
import itertools, numpy as np
def marg_probs(a,b,c,d,n=201):
    x,w=np.polynomial.hermite.hermgauss(n); th=np.sqrt(2)*x; w=w/np.sqrt(np.pi)
    z=a[:,None]*(th[None]-b[:,None]); lg=lambda v: np.log(v) if np.all(v>0) else np.where(v>0,np.log(np.where(v>0,v,1)),-np.inf)
    lP=np.logaddexp(lg(c)[:,None],lg(d-c)[:,None]-np.logaddexp(0,-z)); lQ=np.logaddexp(lg(1-d)[:,None],lg(d-c)[:,None]-np.logaddexp(0,z))
    pats=np.array(list(itertools.product([0,1],repeat=len(a))),float)
    L=np.exp(pats@lP+(1-pats)@lQ); return pats,L@w
def expected_data(a,b,c=None,d=None,N=2000):
    a,b=np.asarray(a,float),np.asarray(b,float); c=np.zeros_like(a) if c is None else np.asarray(c,float); d=np.ones_like(a) if d is None else np.asarray(d,float)
    pats,p=marg_probs(a,b,c,d); f=N*p; n=np.floor(f).astype(int); r=N-n.sum(); n[np.argsort(-(f-n))[:r]]+=1   # largest remainder
    return np.repeat(pats,n,axis=0)
A=np.array([1.2,.8,1.5,1.0,2.0,.7]); B=np.array([-1.5,-.5,0,.5,1,1.5]); C3=np.array([.2,.15,.25,.2,.1,.2])
