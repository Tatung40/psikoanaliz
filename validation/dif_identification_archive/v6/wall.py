# Ball-arithmetic full-ambient-rank certificate at wall witness points (4PL directions a,b,g,u; u=1 except none).
import sys,time,numpy as np
from flint import arb,arb_mat,fmpq,ctx
ctx.prec=160;W=sys.argv[1];t0=time.process_time()
q=lambda s:arb(fmpq(int(round(float(s)*1000)),1000))
AS=[.85,1.25,1.4,.9,1.05,.8,1.3,1,1.5,.95];BS=[-1.6,-1.2,-.8,-.1,.1,.7,1,1.3,1.6,-.6]   # anchors only
G=[0]*10;U=[1]*10
if W=='W1':AS[0]=.1;AS[1]=5                      # a-walls
if W=='W2':BS[5]=6;BS[0]=-6                      # b-walls (slopes .8,.85)
if W=='W3':G[3]=.5                               # g-wall (u-wall by 4PL reflection)
it=[(q(a),q(b),q(g),q(u)) for a,b,g,u in zip(AS,BS,G,U)]
amax=max(AS);bmax=max(abs(b) for b in BS);pi=arb.pi()
d=q(.3) if amax>1.5 else arb(1);H=40 if amax>1.5 else 10
assert (arb(amax)*d<pi/2) is True and amax+bmax+float(d.upper())+1<=13
Z=[arb(k)/H for k in range(-12*H,12*H+1)];w=[(-z*z/2).exp()/(2*pi).sqrt()/H for z in Z]
Mb=(d*d/2).exp()*((2/pi).sqrt()+amax+bmax+d+1);assert (Mb<=20) is True
EQ=2*arb(20)/((2*pi*d*H).exp()-1)+arb(10)**-30;E=arb(0,float(EQ.upper())*1.01)
fac=[]
for a,b,g,u in it:
    rows=[]
    for z in Z:
        t=z-b;L=1/(1+(-a*t).exp());M=1/(1+(a*t).exp());V=L*M*(u-g)
        rows.append((g*M+u*L,(1-g)*M+(1-u)*L,[V*t,-a*V,M,L]))
    fac.append(rows)
def half(js,sub=None,k=0):
    T=[[arb(1)]*len(Z)]
    for j in js:
        if j==sub:f1=[r[2][k] for r in fac[j]];f0=[-x for x in f1]
        else:f1=[r[0] for r in fac[j]];f0=[r[1] for r in fac[j]]
        T=[[x*y for x,y in zip(row,f)] for row in T for f in (f0,f1)]
    return T
wt=lambda T:arb_mat([[x*v for x,v in zip(r,w)] for r in T])
Aw,Bt=wt(half(range(5))),arb_mat(half(range(5,10))).transpose()
P=[x+E for x in (Aw*Bt).entries()];assert all(x.lower()>0 for x in P)
D=[]
for j in range(10):
    for k in range(4):
        X=wt(half(range(5),j,k))*Bt if j<5 else Aw*arb_mat(half(range(5,10),j,k)).transpose()
        D.append([x+E for x in X.entries()])
S=arb_mat([[x/p for x,p in zip(r,P)] for r in D]);J=S*arb_mat(D).transpose();n=J.nrows()
mid=np.array([[float(J[i,j].mid()) for j in range(n)] for i in range(n)]);mid=(mid+mid.T)/2
s=arb(float(np.linalg.eigvalsh(mid)[0])*.99);Aq=[[J[i,j]-(s if i==j else 0) for j in range(n)] for i in range(n)];ok=True
for k in range(n):
    pv=Aq[k][k]
    if not pv.lower()>0:ok=False;break
    for i in range(k+1,n):
        f=Aq[i][k]/pv
        for j in range(k+1,i+1):Aq[i][j]-=f*Aq[j][k]
mid.T.astype('<f8').tofile(f'J{W}.bin')
print(W,'n',n,'d',float(d.mid()),'h 1/%d'%H,'quad %.1e'%float(EQ.upper()),'minP %.2e'%min(float(x.lower()) for x in P),
 'PD certified',ok,'lam_min>=%.4e'%float(s),'cond<=%.2e'%(float(J.trace().upper())/float(s)),'maxrad %.1e'%max(float(x.rad()) for x in J.entries()),'cpu %.1f'%(time.process_time()-t0))
