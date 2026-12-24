"""Additional finite dual witnesses and analytic tail controls."""
from global_dual import *
from math import prod, factorial
from fractions import Fraction as F
from itertools import permutations
def reversible(g):
    c=cells(g);n=int(c.sum());m=2**20
    r=c*m
    faces=[]
    grid=np.arange(4096)
    for i,j in combinations(1<<np.arange(12),2):
        a=grid[(grid&(i+j))==0]
        faces.append((a,a+i,a+j,a+i+j,np.zeros_like(a)))
    for k in range(128):
        guard()
        for ia,ib,ic,id,L in faces[::1 if k%2==0 else -1]:
            a,b,e,d=[r[ix] for ix in (ia,ib,ic,id)]
            # Floor for both signs. Never undo more than the cumulative witness.
            h=np.maximum(-L,(b*e-a*d)//np.maximum(1,a+b+e+d))
            r[ia]+=h;r[id]+=h;r[ib]-=h;r[ic]-=h;L+=h
            assert L.min()>=0
        assert r.min()>=0 and r.sum()==n*m
    # Reconstruct independently from final nonnegative coefficients.
    check=c*m
    for a,b,e,d,L in faces:
        check[a]+=L;check[d]+=L;check[b]-=L;check[e]-=L
    assert np.array_equal(check,r)
    return (ent(r,m*n)/m-ent(c,n)).pair()
def rank(g):
    c=cells(g);x=np.arange(4096)
    A=np.zeros((4,4),dtype=np.int64)
    np.add.at(A,(x%4,(x//8)%4),c)
    def det(M):
        return sum((-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))
                   *prod(int(M[i,p[i]]) for i in range(3)) for p in permutations(range(3)))
    largest=max(abs(det(A[np.ix_(a,b)])) for a in combinations(range(4),3) for b in combinations(range(4),3))
    return dict(table=A.tolist(),max_abs_minor=largest)
def penalty(g,truncate):
    c=cells(g)
    if truncate:c[-1]=0
    n=int(c.sum())
    y=((np.arange(4096)[:,None]>>np.arange(12))&1)
    hits=c@y
    minimum=min(prod(int(t) for t in np.where(x,hits,n-hits)) for x in y[c>0])
    # exp(12)<163000 by Taylor and geometric tail
    assert sum(F(12**j,factorial(j)) for j in range(61))+2*F(12**61,factorial(61))<163000
    return float(up(float(F(400*163000*n**12,minimum*2**60))))
def event(row,g,limit):
    (mu,v),a,d=unpack(row,g)
    y=d[:,1:]
    low=a[:,2]==0; high=a[:,3]==1
    e=y[:,low].any(1)&(1-y[:,high]).any(1)
    h=int(d[e,0].sum());n=int(d[:,0].sum())
    assert h>0 and h<n
    def kl(q):
        return (h*logI(I([h])/n/q)+(n-h)*logI(I([n-h])/n/(1-I(q)))).sum()
    # 34/sigma tail plus sum of departures in selected endpoints
    t=1
    while kl(2.**-t).l<=limit:t+=1
    return dict(low=int(low.sum()),high=int(high.sum()),hits=h,
                event_q_upper=2.**-t,lower=float(kl(2.**-t).l),
                sigma_min=68*(2**t),allowed_endpoint_sum=2.**(-t-1))
def run():
    prior=json.loads(Path('global_dual.json').read_text())['bounds']
    alt=[reversible(g) for g in range(3)]
    U=[max(a['universal'][0],b[0]) for a,b in zip(prior,alt)]
    tail=[]
    for g in (1,2):
        p=penalty(g,False);q=penalty(g,True)
        tail.append(dict(product=float(down(prior[g]['product'][0]-p)),
                      diffuse3=float(down(prior[g]['diffuse3'][0]-q)),penalties=[p,q]))
    rows={}
    for row in data:
        gap=float(np.load(f'jet{row}.npz')['gap'][1])
        b=[min(t['product'],t['diffuse3']) if row<76 else t['product'] for t in tail]
        both=float(sum(map(I,b),I(U[0])).l)
        assert both>gap
        single=[float(sum(map(I,[U[0],U[2-i],b[i]]),I(0)).l) for i in range(2)]
        ev=[event(row,g,float((I(gap)-U[0]-U[3-g]).h)) for g in (1,2)]
        rows[row]=dict(gap=gap,both=both,single=single,event=ev)
    return dict(reversible=alt,universal=U,tail=tail,rows=rows,rank=[rank(g) for g in range(3)],cost=cost())
if __name__=='__main__':print(json.dumps(run()))
