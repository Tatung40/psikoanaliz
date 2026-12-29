import numpy as np, mpmath as mp
from core import equating_kernel as new
mp.mp.dps=500
def cdf(t, d, k):
    w,x,h,m,v=d
    h,m,v=map(mp.mpf,(h,m,v))
    a=mp.sqrt(v/(v+(1 if k=='gaussian' else mp.pi**2/3)*h*h))
    z=[(t-a*mp.mpf(float(xi))-(1-a)*m)/(a*h) for xi in x]
    return sum(mp.mpf(float(wi))*(mp.erfc(-zi/mp.sqrt(2))/2 if k=='gaussian' else 1/(1+mp.exp(-zi))) for wi,zi in zip(w,z))
cases=[]
for k, n, hx, hy in [('gaussian',10,.35,.57),('logistic',60,.246,.32)]:
    w=np.array([.25,.75]); s=(w,np.array([0.,float(n)]),hx,.75*n,.1875*n*n)
    t=(w,np.array([1.,float(n+5)]),hy,1+.75*(n+4),.1875*(n+4)**2)
    for x in [n*.4,n*.5,n*.6]:
        p=cdf(mp.mpf(x),s,k);lo=mp.mpf(-100);hi=mp.mpf(n+100)
        for _ in range(150):
            mid=(lo+hi)/2
            if cdf(mid,t,k)<p:lo=mid
            else:hi=mid
        ref=float((lo+hi)/2)
        b=new._equivalent([x],s,t,k)[0]
        print(k,x,repr(ref),b,abs(b-ref),flush=True)
        cases.append(abs(b-ref))
print('max error',max(cases))
