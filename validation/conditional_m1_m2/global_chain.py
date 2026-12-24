"""Full ordered conditional envelopes on archived points. No fitting."""
from archive_jet import *
from fractions import Fraction as F
from pathlib import Path
from time import time
import os
def guard():
    if time()>float(os.environ["EXTERIOR_DEADLINE"]):raise TimeoutError
orders=[list(range(12)),[*range(1,12),0]]
data={a['row']:a for a in map(json.loads,Path('tube_bounds.jsonl').read_text().splitlines())}
def cat(a,b):return I(np.concatenate([a.l,b.l]),np.concatenate([a.h,b.h]))
def traces(row,g):
    (mu,var),a,d=unpack(row,g)
    z=I(np.arange(-288,289))/24
    theta=mu+I(down(np.sqrt(var)),up(np.sqrt(var)))*z
    w=(-z*z/4).exp()
    w=w*w*I(.3989422804014326,.3989422804014328)/24
    p=[];grad=[]
    for aa,b,c,u in a:
        h=(theta-b)*aa
        L=1/(1+(-h).exp());G=1/(1+h.exp())
        p.append((G*(1-I(c))+L*(1-I(u)),G*c+L*u))
        grad.append((I(u)-c)*G*L)
    return a,d,w,p,grad

def chain(row,g,order,r):
    a,d,W,P,G=traces(row,g)
    f=d[:,0]
    code=np.zeros(len(f),int)
    W=at(W,(None,slice(None)))
    C={};pieces=[]
    for i in order:
        guard()
        J=red(W)+sym(2.**-76)
        low=red(W*G[i])+sym(2.**-58)
        q=red(W*P[i][1])+sym(2.**-76)
        assert np.min(J.l)>0
        p=q/J
        prob=low/J
        n=np.bincount(code,weights=f)
        h=np.bincount(code,weights=f*d[:,i+1])
        # Quantity guaranteed for all points in cube, before width/2 factor.
        # logit drift <= 18r, derivative magnitude >=4 prob exp(-18r).
        miss=ab(I(h)-p*n)
        lo=np.maximum(0,(I(h)-p*n).l)
        other=np.maximum(0,(p*n-I(h)).l)
        v=I(np.maximum(lo,other))-I(n)*18*r/4
        floor=I(np.maximum(0,v.l))
        C[i]=float(red(floor*4*prob*(1-I(18)*r)).l)
        if i in (0,11):
            assert (p.l>0).all() and (p.h<1).all()
        # Full chain control at center: pass to next occupied prefix.
        for count,pr in [(h,p),(n-h,1-p)]:
            keep=count>0
            pieces.append(red(logI(at(pr,keep))*count[keep]))
        if i!=order[-1]:
            j,code=np.unique(2*code+d[:,i+1].astype(int),return_inverse=True)
            W=at(W,j//2)*at(stack(P[i]),j%2)
    return C,sum(pieces,I(0)).pair()

def obstruction(row):
    radius=2.**-15
    x=[[chain(row,g,o,radius) for g in range(3)] for o in orders]
    z=np.load(f'jet{row}.npz')
    c=[]
    for i in range(3,12):
        per=[min(x[o][g][0][i] for o in range(2)) for g in range(3)]
        c.extend(per if i==6 else [float(sum(map(I,per),I(0)).l)])
    assert len(c)==11 and min(c)>0
    # The positive M4 difficulty direction OR the negative one points away
    # from the tube. Take signed [r/2,r] in that coordinate.
    assert data[row]['tube_axis_max']<radius/(2*5)
    # Center physical free b gradient infinity <1e-6 in all four rows.
    # Each respondent sees 9 perturbed items at most.
    r=F(radius);L=F(data[row]['local_loss'][1])
    E=L+2000*(9*r*r/8+11*10*r/10**6)
    import math
    volume=r/2*(2*r)**10
    N=volume*math.prod(map(F,c))*(F(11,2)/E)**11
    intervals=[sum((I(*v) for _,v in y),I(0)) for y in x]
    assert all(h.l<=z['ll'][1] and h.h>=z['ll'][0] for h in intervals)
    return dict(row=row,orders=[v.pair() for v in intervals],c=c,
                slack_upper=float(up(float(E))),box_lower=int(N))
if __name__=='__main__':
    for i in data:
        print(json.dumps(obstruction(i)),flush=True)
