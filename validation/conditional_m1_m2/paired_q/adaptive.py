from fisher import *
from pathlib import Path
from stage_a import table
import inspect
from decimal import Decimal
def rules(mu,v,co):
    a=stack([x[0] for x in co])
    assert min(a.l)>0 and v.l>0
    av=I(max(a.h))*v
    s=min(.5,float((I(1.5)/av).l))
    while (av*s).h>1.5:s=float(down(s))
    D=max(ab(mu-x[1]) for x in co)
    C=float(up(max(1,max(a.h),(I(D)+s*v).h,v.h,a.sum().h,(2/v).h)))
    assert s>0 and np.isfinite(C)
    pi=I(3.1415926535897927,3.141592653589794)
    def ex(x):
        return I(down(float(Decimal(float(x.l)).exp().next_minus())),
                 up(float(Decimal(float(x.h)).exp().next_plus())))
    k=24;L=12
    while True:
        e=(8*I(C)*ex(I(s)*s/2)/(ex(2*pi*s*k)-1)).h
        if e<=2**-91:break
        k+=1
    while True:
        t=(4*I(C)*(L+I(1)/L)*ex(I(-L*L)/2)*I(.3989422804014326,.3989422804014328)).h
        if t<=2**-91:break
        L+=1
    return [s,C,k,L,float(e),float(t)]
def expI(x):
    n=0
    while np.max(ab(x))>64:x=x/2;n+=1
    y=x.exp()
    for _ in range(n):y=y*y
    return y
def blockmm(a,b):
    return sum(mm(at(a,np.s_[:,i:i+4096]),at(b,np.s_[i:i+4096,:])) for i in range(0,a.l.shape[1],4096))
body=inspect.getsource(table)
body=body[body.index('    z=I('):].replace('if law>=2:return P,None','').replace('return P,u','return P,u,D/P')
body=body.replace('(-288,289)','(-L*k,L*k+1)').replace('/24','/k').replace('2.**-58','2.**-90').replace('mm(x*w','blockmm(x*w')
for term in ['(-z*z/4)','(-a*r)','(a*r)']:
    body=body.replace(term+'.exp()','expI'+term)
exec('def integrate(K,mu,v,co,k,L):\n'+body)
def continuous(K,mu,v,co):
    z=rules(mu,v,co)
    return integrate(K,mu,v,co,z[2],z[3])
def retained(g):
    with open('m1_3_1_h0/R.bin','rb') as f:
        f.seek(g*2579008)
        def read(*dims):return I(*np.fromfile(f,'<f8',2*np.prod(dims)).reshape(2,*dims))
        order=np.arange(4096).reshape(64,64).T.ravel()
        P=at(read(4096),order)
        D=at(read(38,4096),np.s_[:,order])
        return P,tr(read(38,38)),D/P
