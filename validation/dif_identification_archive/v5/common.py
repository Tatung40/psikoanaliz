from flint import arb,arb_mat,fmpq,ctx
import math
ctx.prec=100
q=lambda s:arb(fmpq(int(round(float(s)*1000)),1000))
Asl=(.85,1.25,1.1,1.4,.9,1.05,1.2,.8,1.3,1,1.5,.95)
Bdf=(-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6)
MU=(0,-.5,.5);SD=(1,1.2,.9)
def law(K,L,n=1000):
    """protocol 89130351 laws; returns per group items (a,b,g,u'),mu,sd as balls"""
    out=[]
    for G in range(3):
        it=[]
        for j in range(12):
            g=q(.12);up=q(.08) if K==4 else arb(0)
            if L>=1 and j in(0,2,6):g=arb(0)
            if L>=1 and K==4 and j in(1,2,7):up=arb(0)
            a,b=q(Asl[j]),q(Bdf[j])
            if j==2 and G==2:
                inc=q(.4)*(arb(1000)/n).sqrt()
                if L==2:b+=inc
                if L==3:b+=q(.6)
                if L==4:a+=inc
                if L==5:a+=q(.6)
            it.append((a,b,g,up))
        out.append((it,q(MU[G]),q(SD[G])))
    return out
H=10;Z=[arb(j)/H for j in range(-12*H,12*H+1)]
C0=1/(2*arb.pi()).sqrt()/H
Wq=[(-z*z/2).exp()*C0 for z in Z]
R1=arb(0,4e-23);R2=6e-22   # strip bounds: |Im z|<=pi/3.6, a*sd<=1.8, plus |z|>12 tails
def irf(it,mu,sd):
    P=[];
    for a,b,g,up in it:
        rows=[]
        for z in Z:
            t=mu+sd*z-b;L=1/(1+(-a*t).exp());M=1-L
            rows.append((L,M,t))
        P.append(rows)
    return P
def half(it,ir,js):
    """64 x q table of products, first listed item is the most significant bit"""
    T=[[arb(1)]*len(Z)]
    for j in js:
        a,b,g,up=it[j];p1=[g*M+(1-up)*L for L,M,t in ir[j]];p0=[(1-g)*M+up*L for L,M,t in ir[j]]
        T=[[x*y for x,y in zip(row,p)] for row in T for p in (p0,p1)]
    return T
def ptable(it,mu,sd):
    ir=irf(it,mu,sd);A=half(it,ir,range(6));B=half(it,ir,range(6,12))
    X=arb_mat([[x*w for x,w in zip(r,Wq)] for r in A])*arb_mat(B).transpose()
    return ir,A,B,[x+R1 for x in X.entries()]
def lo(x):return float(x.lower())
def hi(x):return float(x.upper())
