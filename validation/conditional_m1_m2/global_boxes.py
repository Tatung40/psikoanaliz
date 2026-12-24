"""Full-chain boxes, keeping the common M1 difficulty linked."""
from global_chain import *
from fisher import mm
def ln(x):
    assert x.l.min()>0
    def endpoint(a):
        v,e=np.frexp(a)
        t=(I(v)-1)/(I(v)+1)
        w=t*t
        p=I(0)
        for j in range(18,-1,-1):
            p=I(1)/(2*j+1)+w*p
        return 2*t*p+sym(1e-18)+I(.6931471805599452,.6931471805599454)*e
    return I(endpoint(x.l).l,endpoint(x.h).h)

def separate(row,g,offset):
    guard()
    a,d,w,P,_=traces(row,g)
    keys,idx=np.unique(d[:,2:].astype(int),axis=0,return_inverse=True)
    rest=w
    for i in range(11):
        rest=rest*at(stack(P[i+1]),keys[:,i])
    (mu,var),co,_=unpack(row,g)
    theta=I(mu)+I(down(np.sqrt(var)),up(np.sqrt(var)))*I(np.arange(-288,289))/24
    aa,b,c,u=map(I,a[0,:])
    assert aa.h<1.6
    X=aa*(theta-b-I(offset[:,None]))
    L=1/(1+(-X).exp());G=1/(1+X.exp())
    py=mm(L*u+G*c,tr(rest))+sym(2.**-76)
    pn=mm(L*(1-u)+G*(1-c),tr(rest))+sym(2.**-76)
    n=np.bincount(idx,weights=d[:,0]);h=np.bincount(idx,weights=d[:,0]*d[:,1])
    def ll(p,q):return red(ln(p)*h+ln(q)*(n-h))
    vals=[ll(py,pn)]
    for r in (2.**-42,2.**-35):
        vals.append(ll(py+66*r,pn+66*r))
    # The rest marginal is identical at the two endpoints.
    p=py/(py+pn)
    left=at(p,slice(None,-1));right=at(p,slice(1,None))
    # If the empirical optimum cannot be ruled out, charge its full upper value.
    freq=I(h)/n
    base=red(rest)+sym(2.**-76)
    emp=ln(base)*n
    for w1 in (h,n-h):
        ok=w1>0
        extra=ln(I(w1[ok])/n[ok])*w1[ok]
        emp.l[ok]=down(emp.l[ok]+extra.l)
        emp.h[ok]=up(emp.h[ok]+extra.h)
    term=ln(py)*h+ln(pn)*(n-h)
    chain=red(I(np.where(freq.l>left.h,term.h[:-1],np.where(freq.h<right.l,term.h[1:],emp.h))))
    return vals,chain

def check(row):
    a,b,c,u=unpack(row,0)[1][0]
    # Inward dyadic endpoints with offsets relative to archived difficulty.
    off=sorted({s*2.**j*(1+k/8) for j in range(-12,4) for s in (-1,1)
                for k in range(8) if -6<F(float(b))+F(s*2.**j*(1+k/8))<6})
    # Include exact physical walls via outward offset differences.
    offset=np.array([float(down(-6-b)),*off,float(up(6-b))])
    guard()
    q=[separate(row,g,offset) for g in range(3)]
    ref=float(np.load(f'jet{row}.npz')['ll'][0])
    lower=offset[:-1];upper=offset[1:]
    okay=(lower>=2**-12)|(upper<=-2**-12)
    assert (~okay).sum()==1
    def summary(upperll):
        ok=upperll<ref
        missed=okay & ~ok
        return dict(excluded=int(sum(ok & okay)),missed=int(sum(missed)),
                    max_missed_offset=float(max(abs(lower[missed]).max(initial=0),abs(upper[missed]).max(initial=0))),
                    max_advantage_over_archive=float(up(upperll[okay].max()-ref)))
    chain=summary(sum((s[1] for s in q),I(0)).h)
    result={}
    for i,r in enumerate((0.,2.**-42,2.**-35)):
        e=sum((s[0][i] for s in q),I(0)).h
        # Curvature minorant -> interpolation upper bound for each fixed nuisance point.
        B=(I(a)+r)*(I(a)+r)*2000/32
        v=I(upper)-lower
        total=I(np.maximum(e[:-1],e[1:]))+B*v*v
        result[str(r)]=summary(total.h)
    return dict(row=row,slabs=int(okay.sum()),independent=chain,linked=result,cost=cost())
if __name__=='__main__':
    for row in data:print(json.dumps(check(row)),flush=True)
