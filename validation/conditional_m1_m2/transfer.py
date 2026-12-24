"""Full physical product-rule jets. Execute from an isolated evidence copy."""
from python_audit import I, np, cost, guard
from fractions import Fraction as F
import math, csv

def traps():
    for q in (10,20,40):
        k=7+(q+13)//14
        A=math.isqrt(119+2*q)+1
        assert (k,A)=={10:(8,12),20:(9,13),40:(10,15)}[q]
        assert (32*F(2)**(-8*k)+F(2)**(-A*A//2)) <= F(2)**(-58-(q-10)//2)
    for d in (1,2,4):
        for m in (12,24):
            # d+m identical uncoupled pairs. Only first nuisance entry perturbed.
            E=F(1,16)
            w=F(1,2)/(1-E)
            assert w-F(1,2) <= E*(1+w)
            assert 1-(F(5,4)-w/2) <= E*(1+w*w)
            assert 1-F(1)==0  # unit perturbation destroys the nuisance pivot
    for n in (1024,2**20):
        x=F(1,32)
        assert n*x*x/2 == (n*x)**2/(2*n)
        assert n*x*x/2 >= F(1,2)
        # f=-x^2(x-2)^2+x^2(3-x)/8. f'(0)=0, f''(0)<0.
        assert -8+F(6,8)<0 and 4*F(1,8)>0
        p=F(1,2);r=p+F(1,1024)
        assert p/r-(1-p)/(1-r)==(p-r)/(r*(1-r))<0
    print("schedule and traps OK")

def jet(K,out):
    z=I(np.arange(-96,97))/8
    wh=(-z*z/4).exp()
    weight=wh*wh*I(.3989422804014326,.3989422804014328)/8
    theta=I(-4)/10+z*11/10
    sd=I(11)/10
    t=z/(2*sd)
    V=I(1)
    G=[I(0),I(0)]
    H=[[I(0),I(0)],[I(0),I(0)]]
    for j in range(12):
        guard()
        a=I(50+j)/50
        x=theta-I(2*j-11)/10
        L=1/(1+(-a*x).exp())
        D=L*(1-L)
        s=1 if j%2 else -1
        P=L if s==1 else 1-L
        start=len(G)
        keys=[0,1]+list(range(start,start+K))
        eta=[a,a*t,x,-a]
        second={(0,2):I(1),(1,1):-a*z/(4*sd*sd*sd),(1,2):t,(2,3):I(-1)}
        dp=[s*D*u for u in eta]+[s*(1-L)]
        if K==4:dp.append(-s*L)
        def dd(i,k):
            if k<4:return s*D*((1-2*L)*eta[i]*eta[k]+second.get((i,k),I(0)))
            if i<4:return -s*D*eta[i]
            return I(0)
        G.extend([I(0)]*K)
        N=len(G)
        H=[row+[I(0)]*K for row in H]+[[I(0)]*N for _ in range(K)]
        idx=dict(zip(keys,range(K+2)))
        for i in range(N):
            for h in range(i,N):
                r=H[i][h]*P
                if h in idx:r=r+G[i]*dp[idx[h]]
                if i in idx:r=r+G[h]*dp[idx[i]]
                if i in idx and h in idx:r=r+V*dd(idx[i],idx[h])
                H[i][h]=r
        G=[g*P+(V*dp[idx[i]] if i in idx else 0) for i,g in enumerate(G)]
        V=V*P
    def integrate(u,b):
        return (weight*u).sum()+I(-b,b)*2**-58
    p=integrate(V,1)
    assert p.l>0 and p.h-p.l<=1e-10
    out.writerow([K,0,0,*p.pair()])
    order=list(range(2,N))+[0,1]
    score=[integrate(G[i],128)/p for i in order]
    for i,g in enumerate(score):
        out.writerow([K,i+1,0,*g.pair()])
        for h in range(i,N):
            r,c=sorted([order[i],order[h]])
            J=g*score[h]-integrate(H[r][c],8192)/p
            out.writerow([K,i+1,h+1,*J.pair()])

if __name__=='__main__':
    traps()
    with open('transfer_py.csv','w',newline='') as f:
        for K in (3,4):jet(K,csv.writer(f))
    print(cost())
