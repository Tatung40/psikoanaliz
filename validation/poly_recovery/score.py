"""Expected information for the quadratic NRM diagnostic, no calibration of size."""
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from .native import OUT, write

d=OUT/'5'
r=json.loads((d/'native.json').read_text())
assert r['passed'] and json.loads((d/'correction/reference.json').read_text())['passed']
z,w=np.asarray(r['z']),np.asarray(r['w'])
p=r['parameters']
P=softmax(z[:,None,None]*p['slopes']+np.asarray(p['intercepts']),axis=2)
x=pd.read_csv(d/'x.csv').to_numpy(int)
counts=np.bincount(x@4**np.arange(8),minlength=4**8)
I=np.zeros((72,72))
mu=np.zeros(72)
S=np.zeros(72)
mass=0.
for start in range(0,4**8,2048):
    b=slice(start,start+2048)
    y=np.arange(b.start,b.stop)[:,None]//4**np.arange(8)%4
    Y=np.eye(4)[y]
    weighted=np.exp(Y.reshape(len(y),32)@np.log(P.reshape(61,32)).T)*w
    den=weighted.sum(1)
    post=weighted/den[:,None]
    columns=[]
    for h in range(3):
        B=post*z**h
        columns.append(Y[:,:,1:].reshape(len(y),24)*B.sum(1)[:,None]-B@P[:,:,1:].reshape(61,24))
    G=np.hstack(columns)
    mass+=den.sum()
    I+=G.T@(G*den[:,None])
    mu+=den@G
    S+=counts[b]@G
A=np.linalg.solve(I[:48,:48],I[:48,48:]).T
V=I[48:,48:]-A@I[:48,48:]
Z=S[48:]-A@S[:48]
T=[]
for k in range(0,24,3):
    j=slice(k,k+3)
    T.append(Z[j]@np.linalg.solve(V[j,j],Z[j])/len(x))
condition=max(np.linalg.cond(I),np.linalg.cond(V))
low=min(np.linalg.eigvalsh(M)[0] for M in (I,V))
write(d/'expected.json',dict(statistic=T,condition=condition,minimum=low,mass=mass,mean=max(abs(mu))))
assert abs(mass-1)<1e-10 and max(abs(mu))<1e-10 and low>0 and condition<=1e8
