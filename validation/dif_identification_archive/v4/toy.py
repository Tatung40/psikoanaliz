import numpy as np
from scipy.stats import binom
# two Bernoulli items, means s+delta and s^2; closed-form null maximiser; exact enumeration only
s0=.6
def psi(c):
    al=1/(c*(1-c));be=4/(1-c*c);W=al/(al+be);J=al*be/(al+be)
    return (1-W)*al/np.sqrt(J),-W*2/(c*(1-c*c))/np.sqrt(J)      # coefficients of (u-c),(v-c^2)
def mle(U,V,a,face):
    # (U+2V)(1-s^2)-(2a-U-V)s(1+s)+(a-V)s(1-s)=0
    A=-(U+2*V)-(2*a-U-V)-(a-V);B=-(2*a-U-V)+(a-V);C=(U+2*V)*1.
    s=(-B-np.sqrt(B*B-4*A*C))/(2*A);s=np.clip(s,.02,.98);return np.maximum(s,s0) if face else s
cells=np.array([(1,1),(1,0),(0,1),(0,0)]);s=s0
p=np.array([s**3,s-s**3,s*s-s**3,1-s-s*s+s**3]);p2=np.array([6*s,-6*s,2-6*s,-2+6*s])
a_,b_=psi(s);ps=a_*(cells[:,0]-s)+b_*(cells[:,1]-s*s);sc=(cells[:,0]-s)/(s*(1-s))+2*(cells[:,1]-s*s)/(s*(1-s*s));I=(p*sc**2).sum()
Aw=(ps*p2).sum()/I;T3=(p*ps*sc**2).sum()/I;C=Aw**2;Sh=Aw*T3
print('toy A %.4f T3 %.4f check E psi^2 %.6f E psi s %.1e'%(Aw,T3,(p*ps**2).sum(),(p*ps*sc).sum()))
def run(K,m,face):
    k=np.arange(m+1);U,V=[x.ravel().astype(float) for x in np.meshgrid(k,k,indexing='ij')]
    P=binom.pmf(U,m,s)*binom.pmf(V,m,s*s);n=K*m;a=n-m
    def SS(c):al,be=psi(c);return al,be
    if K==2:
        c=mle(U,V,a,face);al,be=psi(c);S=U[:,None]*al+V[:,None]*be-m*(c*al+c*c*be)     # S[x1,x2]=S_1(c(x2))
        EV=P@(al**2*s*(1-s)+be**2*s*s*(1-s*s));ET=2*P@S@P/np.sqrt(n)
        ET2=(2*P@(S*S)@P+2*P@(S*S.T)@P)/n
    else:
        ET2=0;ET=0;EV=0
        for x3 in range(len(U)):
            if P[x3]<1e-14:continue
            c=mle(U+U[x3],V+V[x3],a,face);al,be=psi(c)                      # function of the other fold x
            S=U[:,None]*al+V[:,None]*be-m*(c*al+c*c*be)                      # fold1 score, trained on (x2,x3)
            q=P[x3];ET2+=q*(3*P@(S*S)@P+6*P@(S*S.T)@P)/n;ET+=q*3*P@S@P/np.sqrt(n);EV+=q*P@(al**2*s*(1-s)+be**2*s*s*(1-s*s))
    return a*(ET2-ET**2-EV),ET*np.sqrt(n)
for K,ms in ((2,(20,40,80)),(3,(8,14,24))):
    rho=(K-2)/(K-1);na=K/(K-1);pred=C*(3-2*rho+na/2*(1/K+(1-1/K)*rho**2))-Sh
    r=[run(K,m,False)[0] for m in ms];ext=r[2]+(r[2]-r[1])/(ms[2]/ms[1]-1)
    f=[run(K,m,True)[0] for m in ms];fe=f[2]+(f[2]-f[1])/(np.sqrt(ms[2]/ms[1])-1)
    print('K',K,'a*(cross-fold covariance): exact',np.round(r,4),'extrapolated %.4f'%ext,'| full formula %.4f'%pred,'| C only %.4f'%C,'| at a face exact',np.round(f,4),'sqrt-extrap %.4f'%fe)
