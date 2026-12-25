"""Independent decimal product likelihood; no EM code, no statistical draws."""
from decimal import Decimal as D, localcontext
import numpy as np
from .kernel import Objective


def precision():
    x = np.array([[1,np.nan],[0,1],[1,0],[np.nan,0]],float)
    v = np.array([1.9,1.5,-.5,1.,1e-7,.1,.87,.9999999])
    f = Objective(x,4,False)
    ll,_,g,I,_ = f.value(v)
    with localcontext() as ctx:
        ctx.prec = 88
        def prob(p):
            s = D(0)
            for row in x:
                m = D(0)
                for z,w in zip(f.nodes,f.w):
                    r = D(float(w))
                    for i,y in enumerate(row):
                        if np.isnan(y):
                            continue
                        u = (p[i]*(D(float(z))-p[2+i])).exp()
                        P = (p[i+4]+p[i+6]*u)/(1+u)
                        r *= P if y else 1-P
                    m += r
                s += m.ln()
            return s
        h = D('1e-19')
        p = np.array([D(float(a)) for a in v])
        H = np.eye(8,dtype=int).astype(object)*h
        base = prob(p)
        G = np.array([float((prob(p+d)-prob(p-d))/(2*h)) for d in H])
        A = np.empty_like(I)
        for i,d in enumerate(H):
            for j,e in enumerate(H[:i+1]):
                A[i,j]=A[j,i]=float((prob(p+d-e)+prob(p-d+e)-prob(p+d+e)-prob(p-d-e))/(4*h*h))
        gaps = [float(np.max(abs(a-b)/np.maximum(1.,abs(b)))) for a,b in
                [(ll,float(base)),(g,G),(I,A)]]
        if not max(gaps)<=1e-12:
            raise ArithmeticError(gaps)
        return gaps
