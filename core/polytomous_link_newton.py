"""One stationarity correction around the locked full-delta solver."""
import numpy as np
from core import irt_polytomous_link_kernel as kernel


def correct(result,center,V,family,t,w):
    if result["passed"] or not result["gradient_max"]>1e-8:
        return result
    v=np.r_[result["AB"],center]
    if not np.all(np.isfinite(v)) or v[0]<=0 or not np.isfinite(V).all():
        return result
    def parts(v):
        a=kernel.derivative(v,family,"SL",t,w,.001)
        b=kernel.derivative(v,family,"SL",t,w,.0005)
        G=(4*b-a)/3
        H=(G[:,:2]+G[:,:2].T)/2
        eig=np.linalg.eigvalsh(H)
        if eig[0]<=0 or eig[-1]/eig[0]>1e8 or not np.isfinite(G).all():
            raise ValueError("Hessian")
        return G,H,eig[-1]/eig[0],np.max(abs(a-b))/np.max(abs(G))
    try:
        value,g=kernel.objective_gradient(v,family,"SL",t,w)
        _,H,_,stability=parts(v)
        if not stability<=.001:
            return result
        v[:2]-=np.linalg.solve(H,g)
        if not v[0]>0 or not np.isfinite(v).all():
            return result
        new,grad=kernel.objective_gradient(v,family,"SL",t,w)
        if not (np.isfinite([new,value]).all() and new<=value and max(abs(grad))<=1e-8):
            return result
        G,H,condition,stable=parts(v)
        D=-np.linalg.solve(H,G[:,2:])
        C=D@V@D.T
        if not (stable<=.001 and np.linalg.eigvalsh(C)[0]>0):
            return result
        return dict(result,passed=True,AB=v[:2].tolist(),covariance=C.tolist(),
                    SE=np.sqrt(C.diagonal()).tolist(),Jacobian=D.tolist(),
                    gradient_max=float(max(abs(grad))),condition=float(condition),
                    stability=float(stable),correction="SL Newton",original_gradient=result["gradient_max"])
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        return result


def solve(center,V,family,method,t,w):
    raw=kernel.solve(center,V,family,method,t,w)
    return correct(raw,center,V,family,t,w) if method=="SL" else raw
