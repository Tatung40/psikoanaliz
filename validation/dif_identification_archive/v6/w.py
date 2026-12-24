# Ball-arithmetic certificate: full-rank Jacobian of the 10-anchor reference law under N(0,1)
# at all anchor g=0 (3PL, u=1 fixed) / g=0,u=1 (4PL); every ambient direction a,b,g(,u) kept.
import sys,time,numpy as np
from flint import arb,arb_mat,fmpq,ctx
ctx.prec=128;K=int(sys.argv[1]);t0=time.process_time()
q=lambda s:arb(fmpq(int(round(float(s)*1000)),1000))
AS=[.85,1.25,1.1,1.4,.9,1.05,1.2,.8,1.3,1,1.5,.95];BS=[-1.6,-1.2,-.4,-.8,-.1,.1,.4,.7,1,1.3,1.6,-.6]
anc=[0,1,3,4,5,7,8,9,10,11]                      # studied M3,M7 removed
it=[(q(AS[j]),q(BS[j]),arb(0),arb(1)) for j in anc]
assert len(set(AS[j] for j in anc))==10 and len(set(BS[j] for j in anc))==10
H=10;Z=[arb(k)/H for k in range(-120,121)];pi=arb.pi();w=[(-z*z/2).exp()/(2*pi).sqrt()/H for z in Z]
# Trefethen-Weideman Thm 5.1, strip |Im z|<d=1: a_max*d=1.5<pi/2 => |L|,|1-L|<=1, |pattern factor|<=1,
# |deriv factor|<=max(1,a,|x-b|+d); M<=e^{d^2/2}*(E|X|+a_max+b_max+d+1)<=10. Truncation |z|>12: <=1e-30.
d=arb(1);amax=max(a for a,b,g,u in it);bmax=max(abs(b) for a,b,g,u in it)
assert (amax*d<=pi/2) is True
Mb=(d*d/2).exp()*((2/pi).sqrt()+amax+bmax+d+1);assert (Mb<=10) is True
EQ=2*arb(10)/((2*pi*d*H).exp()-1)+arb(10)**-30;E=arb(0,float(EQ.upper())*1.01)
fac=[]
for a,b,g,u in it:
    rows=[]
    for z in Z:
        t=z-b;L=1/(1+(-a*t).exp());M=1/(1+(a*t).exp());V=L*M*(u-g)
        rows.append((g*M+u*L,(1-g)*M+(1-u)*L,[V*t,-a*V,M,L][:K]))
    fac.append(rows)
def half(js,sub=None,k=0):
    T=[[arb(1)]*len(Z)]
    for j in js:
        if j==sub:f1=[r[2][k] for r in fac[j]];f0=[-x for x in f1]
        else:f1=[r[0] for r in fac[j]];f0=[r[1] for r in fac[j]]
        T=[[x*y for x,y in zip(row,f)] for row in T for f in (f0,f1)]
    return T
wt=lambda T:arb_mat([[x*v for x,v in zip(r,w)] for r in T])
A0,B0=half(range(5)),half(range(5,10));Aw,Bt=wt(A0),arb_mat(B0).transpose()
P=[x+E for x in (Aw*Bt).entries()]
assert all(x.lower()>0 for x in P)
D=[]
for j in range(10):
    for k in range(K):
        X=wt(half(range(5),j,k))*Bt if j<5 else Aw*arb_mat(half(range(5,10),j,k)).transpose()
        D.append([x+E for x in X.entries()])
S=arb_mat([[x/p for x,p in zip(r,P)] for r in D]);J=S*arb_mat(D).transpose();n=J.nrows()
mid=np.array([[float(J[i,j].mid()) for j in range(n)] for i in range(n)]);mid=(mid+mid.T)/2
s=arb(float(np.linalg.eigvalsh(mid)[0])*.99)
Aq=[[J[i,j]-(s if i==j else 0) for j in range(n)] for i in range(n)];ok=True
for k in range(n):                                  # ball LDL^T: all pivots certified >0 => J-sI PD
    pv=Aq[k][k]
    if not pv.lower()>0:ok=False;break
    for i in range(k+1,n):
        f=Aq[i][k]/pv
        for j in range(k+1,i+1):Aq[i][j]-=f*Aq[j][k]
mid.T.astype('<f8').tofile(f'J{K}.bin')
print(K,'n',n,'quad bound %.2e'%float(EQ.upper()),'min P %.3e'%min(float(x.lower()) for x in P),
 'PD(J-sI) certified',ok,'lam_min>=%.4e'%float(s),'cond<=%.3e'%(float(J.trace().upper())/float(s)),
 'max rad %.1e'%max(float(x.rad()) for x in J.entries()),'cpu %.1f'%(time.process_time()-t0))
