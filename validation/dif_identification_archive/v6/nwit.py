# Ball certificate: full rank of the n-anchor reference law Jacobian at registered law 0 (N(0,1)), all ambient directions.
import sys,time,numpy as np
from flint import arb,arb_mat,fmpq,ctx
ctx.prec=160;K=int(sys.argv[1]);n=int(sys.argv[2]);t0=time.process_time()
q=lambda s:arb(fmpq(int(round(float(s)*1000)),1000))
AS=[.85,1.25,1.4,.9,1.05,.8,1.3,1,1.5,.95][:n];BS=[-1.6,-1.2,-.8,-.1,.1,.7,1,1.3,1.6,-.6][:n]  # anchors M1,M2,M4,...
it=[(q(a),q(b),q(.12),q(.92) if K==4 else arb(1)) for a,b in zip(AS,BS)]
pi=arb.pi();d=arb(1);H=10;amax=max(AS);bmax=max(abs(b) for b in BS);assert (arb(amax)*d<pi/2) is True
Z=[arb(k)/H for k in range(-12*H,12*H+1)];w=[(-z*z/2).exp()/(2*pi).sqrt()/H for z in Z]
Mb=(d*d/2).exp()*((2/pi).sqrt()+amax+bmax+d+1);assert (Mb<=20) is True
EQ=2*arb(20)/((2*pi*d*H).exp()-1)+arb(10)**-30;E=arb(0,float(EQ.upper())*1.01)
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
h1=list(range((n+1)//2));h2=list(range((n+1)//2,n))
wt=lambda T:arb_mat([[x*v for x,v in zip(r,w)] for r in T])
Aw,Bt=wt(half(h1)),arb_mat(half(h2)).transpose()
P=[x+E for x in (Aw*Bt).entries()];assert all(x.lower()>0 for x in P)
D=[]
for j in range(n):
    for k in range(K):
        X=wt(half(h1,j,k))*Bt if j in h1 else Aw*arb_mat(half(h2,j,k)).transpose()
        D.append([x+E for x in X.entries()])
S=arb_mat([[x/p for x,p in zip(r,P)] for r in D]);J=S*arb_mat(D).transpose();N=J.nrows()
mid=np.array([[float(J[i,j].mid()) for j in range(N)] for i in range(N)]);mid=(mid+mid.T)/2
s=arb(float(np.linalg.eigvalsh(mid)[0])*.99);ok=float(s.mid())>0
Aq=[[J[i,j]-(s if i==j else 0) for j in range(N)] for i in range(N)]
for k in range(N):
    pv=Aq[k][k]
    if not (ok and pv.lower()>0):ok=False;break
    for i in range(k+1,N):
        f=Aq[i][k]/pv
        for j in range(k+1,i+1):Aq[i][j]-=f*Aq[j][k]
mid.T.astype('<f8').tofile(f'Jn{K}_{n}.bin')
print(K,n,'cells',2**n,'params',N,'PD certified',ok,'lam_min>=%.4e'%float(s),'cond<=%.2e'%(float(J.trace().upper())/max(float(s),1e-300)),
 'maxrad %.1e'%max(float(x.rad()) for x in J.entries()),'cpu %.1f'%(time.process_time()-t0))
