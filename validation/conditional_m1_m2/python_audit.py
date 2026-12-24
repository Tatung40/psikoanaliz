"""Independent native-array exporter and outward interval strip integral."""
import math, time, csv, ctypes, json, sys
from decimal import Decimal as D, getcontext
import numpy as np
from scipy.special import logsumexp
getcontext().prec=50
start=time.process_time()
def rss():
    size=ctypes.c_size_t
    x=(size*16)()
    x[0]=ctypes.sizeof(x)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(x),ctypes.sizeof(x))
    return x[1]
def cost():
    return [time.process_time()-start,rss()]
def guard():
    if time.process_time()-start>300: raise TimeoutError
def down(x):return np.nextafter(x,-np.inf)
def up(x):return np.nextafter(x,np.inf)
class I:
    def __init__(s,a,b=None):
        s.l=np.asarray(a,float);s.h=s.l if b is None else np.asarray(b,float)
    def __add__(s,y):
        y=iv(y);return I(down(s.l+y.l),up(s.h+y.h))
    __radd__=__add__
    def __neg__(s):return I(-s.h,-s.l)
    def __sub__(s,y):return s+-iv(y)
    def __rsub__(s,y):return iv(y)+-s
    def __mul__(s,y):
        y=iv(y);a=s.l*y.l;b=s.l*y.h;c=s.h*y.l;d=s.h*y.h
        return I(down(np.minimum(np.minimum(a,b),np.minimum(c,d))),up(np.maximum(np.maximum(a,b),np.maximum(c,d))))
    __rmul__=__mul__
    def __truediv__(s,y):
        y=iv(y);assert np.all(y.l>0)
        return s*I(down(1/y.h),up(1/y.l))
    def __rtruediv__(s,y):return iv(y)/s
    def sum(s):
        # error-free outward pairwise tree
        l,h=s.l,s.h
        while len(l)>1:
            if len(l)%2:l=np.r_[l,0];h=np.r_[h,0]
            l=down(l[::2]+l[1::2]);h=up(h[::2]+h[1::2])
        return I(l[0],h[0])
    def pair(s):return [float(s.l),float(s.h)]
    def log(s):
        assert s.l>0
        return I(down(float(D(float(s.l)).ln().next_minus())),up(float(D(float(s.h)).ln().next_plus())))
    def exp(s):
        # factorial Taylor on [-1,1], remainder <3/23!, then six squarings
        assert np.max(np.abs([s.l,s.h]))<=64
        a=s/64;v=I(1)
        for i in range(22,0,-1):v=1+a*v/i
        v=v+I(-2e-22,2e-22)
        for _ in range(6):v=v*v
        return v
def iv(x):return x if isinstance(x,I) else I(x)
def emit(out,k,z):
    for i,w in enumerate(z):out.writerow([k,i,*w.pair()])
def make():
    with open('nodes.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['group','q','x','weight'])
        for g,(mu,sd) in enumerate([(0,1),(-.4,1.1),(.4,.9)]):
            for q in (61,201):
                z,a=np.polynomial.hermite_e.hermegauss(q);l=np.log(a)
                if q==61:l=l-.5*((z-mu)/sd)**2-np.log(sd)+.5*z*z
                else:z=mu+sd*z
                for x,p in zip(z,np.exp(l-logsumexp(l))):w.writerow([g,q,float(x),float(p)])
def m1():
    make();nodes=np.genfromtxt('nodes.csv',delimiter=',',skip_header=1)
    with open('python_m1.csv','w',newline='') as f:
        out=csv.writer(f);out.writerow(['key','jet','lo','hi'])
        for group in range(3):
            for q in (0,61,201):
                if q:
                    a=nodes[(nodes[:,0]==group)&(nodes[:,1]==q)];x=I(a[:,2]);w=I(a[:,3]);err=0
                else:
                    z=I(np.arange(-480,481))/48
                    w=(-z*z/2).exp()*I(.3989422804014326,.3989422804014328)/48
                    x=I([0,-4,4][group])/10+z*[10,11,9][group]/10;err=2e-23
                    if group==0:emit(out,'anchors',[w.sum()+I(-err,err),(w/(1+(-z).exp())).sum()+I(-err,err)])
                for shift in (0,1):
                    L=[1/(1+(-(x-I(2*j-11)/10-I(shift)/32)*(50+j)/50).exp()) for j in range(12)]
                    for face,(a,b) in enumerate([(1,10),(0,10),(1,9),(0,9),(1,10),(0,10)]):
                        for pattern in range(3):
                            guard();v=I(1);d=I(0);e=I(0)
                            for j,l in enumerate(L):
                                slope=I(50+j)/50;sign=1 if pattern==2 or pattern==1 and j%2 else -1
                                P=I(a)/10+l*(b-a)/10
                                if sign<0:P=1-P
                                dp=-slope*l*(1-l)*(b-a)*sign/10
                                dd=-slope*(1-2*l)*dp
                                e,d,v=e*P+2*d*dp+v*dd,d*P+v*dp,v*P
                            p,r,t=[(w*g).sum()+I(-err,err)*k for g,k in zip((v,d,e),(1,4,32))]
                            emit(out,f'{group}_{q}_{shift}_{face}_{pattern}',[p,r,t,p.log(),r/p,(r/p)*(r/p)-t/p])
                    f.flush()
if __name__=='__main__':
    m1();print('M1',cost())
