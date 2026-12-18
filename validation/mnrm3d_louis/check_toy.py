"""Small deterministic independent scalar and score-derivative check; no fit."""
import numpy as np
from scipy.special import logsumexp
from louis import information
rng=np.random.default_rng(514);v=rng.normal(0,.25,75);v[-3:]=[.2,-.15,.1]
x=rng.integers(0,4,(17,12));x[np.arange(17),np.arange(17)%12]=-1
z,w=np.polynomial.hermite.hermgauss(3);z*=np.sqrt(2);w/=np.sqrt(np.pi)
nodes=np.stack(np.meshgrid(z,z,z,indexing="ij"),axis=-1).reshape(-1,3);weights=np.einsum("i,j,k->ijk",w,w,w).ravel()
def scalar(v):
    q=v[:72].reshape(12,6);a=np.c_[np.zeros(12),q[:,:3]];d=np.c_[np.zeros(12),q[:,3:]]
    t=nodes[:,np.repeat(np.arange(3),4),None]*a+d
    t=t-logsumexp(t,axis=2,keepdims=True)
    r,s,u=v[-3:];K=np.linalg.inv([[1,r,s],[r,1,u],[s,u,1]])
    lm=np.log(weights)-.5*np.sum((nodes@K-nodes)*nodes,axis=1);lm-=logsumexp(lm)
    ll=0.
    for row in x:
        l=lm.copy()
        for j,y in enumerate(row):
            if y>=0:l+=t[:,j,y]
        ll+=logsumexp(l)
    return ll
ll,g,I=information(v,x,nodes,weights);assert abs(ll-scalar(v))<1e-10
g0=[];H=np.empty((75,75));h=1e-5
for i in range(75):
    d=np.eye(75)[i]*h
    g0.append((scalar(v+d)-scalar(v-d))/(2*h))
    H[:,i]=(information(v+d,x,nodes,weights)[1]-information(v-d,x,nodes,weights)[1])/(2*h)
assert max(abs(g-np.array(g0)))<1e-7
assert np.max(abs(I+H))<1e-7
print("LOUIS_TOY_PASS score_gap",max(abs(g-np.array(g0))),"information_gap",np.max(abs(I+H)))
