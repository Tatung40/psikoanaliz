"""Exact rational witnesses for joint BVLS. No solver accuracy assumption."""
from python_audit import *
from fractions import Fraction as F
from itertools import product
from scipy.optimize import lsq_linear
S=2**32
Q=10**24
# Machin pi and monotone square root by integer comparison.
def atan(q):
    a=sum(F((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(48))
    return a,a+F(1,97*q**97)
a,b=atan(5);c,d=atan(239)
def root(x):
    z=math.isqrt(int(x*Q**2));return F(z,Q),F(z+(F(z,Q)**2<x),Q)
cl=root(1/(2*(16*b-4*c)))[0];cu=root(1/(2*(16*a-4*d)))[1]
def cdf(x):
    if x<0:
        a,b=cdf(-x);return 1-b,1-a
    assert x<=4
    term=x;v=F(0)
    for i in range(80):
        v+=term/(2*i+1);term*= -x*x/F(2*i+2)
    return F(1,2)+cl*v,F(1,2)+cu*(v+term/161)
def survival(x):
    l,h=root(F(x));return 1-cdf(h)[1],1-cdf(l)[0]
def anchors():
    for t in [F(2),F(9,2)]:
        for d in [1,2,4]:
            if d==1:l,h=[2*v for v in survival(t)]
            else:
                x=D(t.numerator)/D(t.denominator)/2
                l,h=[F(z)*(1+(d==4)*t/2) for z in ((-x).exp().next_minus(),(-x).exp().next_plus())]
            yield [d,float(t),down(float(l)),up(float(h))]
        x,y=survival(t-1);z,w=survival(9 if t==2 else 16)
        yield [0,float(t),down(float(x+z)),up(float(y+w))]
def run(d,m,n):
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
        assert low<=high
        return low,high,u,k
    ql,qh,_,_=witness([])
    assert 0<=ql<=qh<=sum(y*y for y in Y)
    mass=[cdf(F(8*i,n)-4) for i in range(n+1)]
    weights=[int((b[0]-a[1])*Q) for a,b in zip(mass,mass[1:])]
    assert min(weights)>0
    out=[[0,0],[0,0]];gap=0;h=4*M//n
    for ids in product(range(n),repeat=d):
        guard();X=[(2*i+1-n)*h for i in ids]
        l,u,z,k=witness(X);gap=max(gap,u-l)
        # Zero primal and dual are always feasible in shifted coordinates.
        assert max(0,l)<=min(u,sum(a*a for a in X+Y))
        base=sum(x*x for x in X)
        low=base+ql-u-2*h*sum(abs(t)*(M//S) for t in z)
        high=base+qh-l+2*h*sum(abs(x+t) for x,t in zip(X,k))+d*h*h
        assert low<=high
        w=math.prod(weights[i] for i in ids)
        for j,t in enumerate((2*M*M,9*M*M//2)):
            if low>=t:out[j][0]+=w
            if high<t:out[j][1]+=w
    return [[d,m,t,down(float(F(a,Q**d))),up(float(1-F(b,Q**d))),gap/M**2,n**d+1] for t,(a,b) in zip([2,4.5],out)]
if __name__=='__main__':
    print('anchors',list(anchors()),flush=True)
    with open('python_m2.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['d','m','t','lo','hi','gap','projections'])
        for d,n in [(1,32),(2,16),(4,8)]:
            for m in [12,24]:
                rows=run(d,m,n);w.writerows(rows);f.flush();print(rows,cost(),flush=True)
