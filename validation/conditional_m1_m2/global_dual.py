"""Finite integer entropy witnesses, not a fitted probability model."""
from global_chain import *
from itertools import combinations
def cells(g):
    y=unpack(44,g)[2]
    for i in (45,76,77):assert np.array_equal(y,unpack(i,g)[2])
    c=np.zeros(4096,dtype=np.int64)
    c[y[:,1:].astype(int)@(1<<np.arange(12))]=y[:,0].astype(int)
    assert c.sum()==(1200 if not g else 400)
    return c
def ent(a,n):
    x=I(a[a>0])
    return -(x*logI(x/n)).sum()
def product(c):
    n=int(c.sum());z=np.arange(4096)
    b=[int(c[(z>>j)&1==1].sum()) for j in range(12)]
    return sum((ent(np.array([v,n-v]),n) for v in b),I(0))
def dual(g):
    guard()
    c=cells(g)
    n=int(c.sum());H=ent(c,n)
    m=2**20
    r=c*m
    grid=np.arange(4096)
    faces=[]
    for i,j in combinations(1<<np.arange(12),2):
        a=grid[(grid&(i+j))==0]
        faces.append((a,a+i,a+j,a+i+j))
    for k in range(32):
        guard()
        for ia,ib,ic,id in faces:
            a,b,e,d=[r[ix] for ix in (ia,ib,ic,id)]
            h=np.maximum(0,b*e-a*d)//np.maximum(1,a+b+e+d)
            r[ia]+=h;r[id]+=h;r[ib]-=h;r[ic]-=h
        assert r.min()>=0 and r.sum()==m*n
    out=dict(group=g,sat=H.pair(),universal=(ent(r,n*m)/m-H).pair(),product=(product(c)-H).pair())
    # Under 3PL, a diffuse SD leaves a mixture of a low product and all ones.
    # Condition away all ones. The discarded product mass is <=2^-12.
    t=c.copy();t[-1]=0
    N=int(t.sum())
    out["diffuse3"]=(product(t)-ent(t,N)+logI(I([4095])/4096).sum()*N).pair()
    return out
if __name__=='__main__':
    print(json.dumps(dict(bounds=[dual(g) for g in range(3)],cost=cost())))
