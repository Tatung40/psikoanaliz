"""M2 only. Exact rational BVLS witnesses and outward normal series."""
from gaussian import F, anchors, cdf, lsq_linear, math, np, I, up, down, cost, guard, json, time
S=2**47
N=4096
def norm(v):return sum(x*x for x in v)
def dot(v,w):return sum(x*y for x,y in zip(v,w))
def enc(t):
    a=np.asarray(t,float)
    return I(down(a),up(a))
def sqrt(t):
    assert np.all(t.l>=0)
    return I(np.maximum(0,down(np.sqrt(t.l))),up(np.sqrt(t.h)))
def central(x):
    # 2 Phi(x) - 1. After term 100, ratios <=16/203.
    assert np.max(np.abs([x.l,x.h]))<=4.01
    z=x*x
    v=I(1)
    for k in range(100,0,-1):v=1+z*v/(2*k+1)
    density=(-z/2).exp()*I(.3989422804014326,.3989422804014328)
    return 2*density*x*(v+I(0,1e-50)),2*density*x
def prob(offset,a,v2,t,d):
    lam=v2/(a*a)
    h=(t-offset)/a+lam
    # Exact saturation at support, including intervals straddling zero.
    x=sqrt(I(np.maximum(0,h.l),np.maximum(0,h.h)))
    c,step=central(x)
    df=1
    if d==4:
        c=c-step;df=3;step=step*x*x/df
    w=(-lam/2).exp();mass=I(0);tail=I(0)
    for j in range(16):
        mass=mass+w;tail=tail+w*(1-c)
        c=c-step;df+=2;step=step*x*x/df
        w=w*lam/(2*(j+1))
    return I(tail.l,(tail+(1-mass)).h)
def checks():
    for m in (12,24):
        for sign in (-1,1):
            r=F(7*sign,10)
            for x in (-1,1):
                u=x/(1+r*r) if x*r>0 else F(x)
                w=[max(0,-r*u)]+[0]*(m-1)
                b=-r*u-w[0]
                assert b<=0 and all(v>=0 for v in w)
                assert (x-u)**2+b*b==-2*b*r*x-b*b-(r*b)**2
                assert x*x-(x-u)**2-b*b==(F(100,149) if sign*x>0 else 1)
    for m in (2,6):
        for p,expected in [([1]+[None]*(m-1),[m]+[None]*(m-1)),
            ([1,1]+[None]*(m-2),[m,m]+[None]*(m-2)),
            ([3,1]+[None]*(m-2),[max(m,3*(m-1)),m]+[None]*(m-2))]:
            adj=[None]*m;v=0
            for k,i in enumerate(sorted(range(m),key=lambda i:p[i] or 100)):
                v=max(v,(m-k)*(p[i] or 100))
                if p[i]:adj[i]=min(100,v)
            assert adj==expected
    assert not any(x*x>=9 for x in range(-2,3)) and 1-cdf(F(3))[1]>0
    values=list(anchors())
    for _,t,l,h in (v for v in values if v[0]==0):
        a=F('0.16000515196308' if t==2 else '0.03071608581153')
        b=F('0.16000515196309') if t==2 else a
        assert (l>a+F(5,10**15))==(t==2)
        assert b-F(5,10**15)<=l<=h<=b+F(5,10**15)
    return values
def run(d,m,refine=False):
    cpu=time.process_time()
    # All verified residuals in units 1/M, all objectives in units 1/M^2.
    L=math.lcm(*range(1,m+d+1),3*m);M=L*S*4*m
    R=[[(-1)**(i+j)*(L//(i+j)) for j in range(1,d+1)] for i in range(1,m+1)]
    y=[(-1)**i*(M//i) for i in range(1,m+1)]
    lo=[0 if i%2 else -2*S for i in range(1,m+1)]
    def H(w):return [(v*3*m+sum(w))*(M//(3*m*S)) for v in w]
    Y=[a-b for a,b in zip(y,H(lo))]
    A=np.eye(m)+np.ones((m,m))/(3*m);B=np.asarray(R,float)/L
    C=np.block([[np.eye(d),np.zeros((d,m))],[B,A]])
    def witness(X):
        rhs=np.array((X or [])+Y,dtype=float)/M
        mat=C if X else A
        sol=lsq_linear(mat,rhs,bounds=(np.r_[np.full(len(X),-np.inf),np.zeros(m)],np.inf),method='bvls',tol=1e-12).x
        u=[round(float(z)*S) for z in sol[:len(X)]]
        w=[max(0,round(float(z)*S)) for z in sol[len(X):]]
        r=[p-q-sum(v*t for v,t in zip(row,u))*4*m for p,q,row in zip(Y,H(w),R)]
        v=[max(0,round(-(3*m*z+sum(r))*S/(3*m*M))) for z in r]
        # b=-H^{-1}v, hence H'b=-v exactly.
        b=[(sum(v)-4*m*z)*L for z in v]
        k=[sum(row[j]*(z//L) for row,z in zip(R,b)) for j in range(len(X))]
        low=sum(z*(2*p-z) for p,z in zip(Y,b))-sum(t*(2*x+t) for x,t in zip(X,k))
        high=sum(z*z for z in r)+sum((x-t*(M//S))**2 for x,t in zip(X,u))
        # Strict containment of the complete tight interval, exact integers.
        loose=[-75*M]*m
        ka=[sum(row[j]*(z//L) for row,z in zip(R,loose)) for j in range(len(X))]
        dl=sum(z*(2*p-z) for p,z in zip(Y,loose))-sum(t*(2*x+t) for x,t in zip(X,ka))
        pl=norm(X)+norm([p-q for p,q in zip(Y,H([100*S]*m))])
        assert dl<=low<=high<=pl
        return low,high,[v*(M//S) for v in u],k,r
    ql,qh,*_=witness([])
    count=1;gap=qh-ql
    out=[]
    if d==1:
        for t in [2,F(9,2)]:
            lower=upper=F(0)
            for sign in (-1,1):
                a,b=F(0),F(4)
                for step in range(40):
                    v=a if step==0 else b if step==1 else (a+b)/2
                    x=int(sign*v*M)
                    l,h,*_=witness([x]);count+=1;gap=max(gap,h-l)
                    if x*x+ql-h>=t*M*M:
                        assert step!=0
                        b=v
                    elif x*x+qh-l<t*M*M:
                        assert step!=1
                        a=v
                    else:raise ArithmeticError('unresolved root')
                lower+=1-cdf(b)[1];upper+=1-cdf(a)[0]
            out.append([float(t),down(float(lower)),up(float(upper))])
    else:
        v=[100,-75,61,-52][:d];V=norm(v)
        def perp(a):return F(norm(a)*V-dot(a,v)**2,V*M*M)
        a=1-sum(F(norm(row)*V-dot(row,v)**2,V*L*L) for row in R)
        if refine:
            assert (d,m)==(4,24)
            rows=[[F(y*V-dot(row,v)*z,L*V) for y,z in zip(row,v)] for row in R]
            tr=sum(dot(i,j)**2 for i in rows for j in rows)
            a=1-sqrt(enc(tr))
            assert a.l>0
        else:
            assert a>0
            a=enc(a)
        rt=math.sqrt(V);data=[]
        for i in range(N):
            guard()
            mid=(2*i+1-N)*4/N
            X=[round(mid*x/rt*S)*(M//S) for x in v]
            l,h,u,k,r=witness(X);count+=1;gap=max(gap,h-l)
            z=[sum(row[j]*t for row,t in zip(R,r)) for j in range(d)]
            lower=F(ql-norm(u)-norm(r),M*M)
            upper=F(qh-l-2*dot(k,X),M*M)
            data.append([lower,F(dot(u,v),M),perp(z)/(L*L),upper,F(dot(k,v),M),perp(k)])
        b,c,f,g,k,j=map(enc,zip(*data))
        repeat=8 if refine else 1
        if refine:
            b,c,f,g,k,j=[I(np.repeat(x.l,8),np.repeat(x.h,8)) for x in (b,c,f,g,k,j)]
        ends=np.linspace(-4,4,N*repeat+1);s=I(ends[:-1],ends[1:])
        upper=s*s+g+2*s*k/sqrt(I(V))
        if refine:
            cuts=[x*x+g+2*x*k/sqrt(I(V)) for x in (I(ends[:-1]),I(ends[1:]))]
            upper=I(np.maximum(cuts[0].h,cuts[1].h))
        mass=central(I(ends))[0]/2
        weights=I(mass.l[1:],mass.h[1:])-I(mass.l[:-1],mass.h[:-1])
        assert np.min(weights.l)>0
        for t in (2,4.5):
            lo=prob(b+2*s*c/sqrt(I(V)),a,f,t,d)
            hi=prob(upper,I(1),j,t,d)
            out.append([t,float((weights*lo).sum().l),float((1-(weights*(1-hi)).sum()).h)])
    assert all(0<=l<=h<=1 for t,l,h in out)
    return dict(d=d,m=m,intervals=out,loose_contains=count,gap_upper=up(float(F(gap,M*M))),cpu=time.process_time()-cpu,peak=cost()[1])
if __name__=='__main__':
    if '--refine' in __import__('sys').argv:
        print(json.dumps(run(4,24,True)))
        raise SystemExit
    print(json.dumps(dict(anchors=checks(),sign=True,holm=True,zero_trap=True)))
    for d in [1,2,4]:
        for m in [12,24]:print(json.dumps(run(d,m)),flush=True)
    print(json.dumps(dict(total=cost())))
