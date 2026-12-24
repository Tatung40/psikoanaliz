"""H1 delta first, followed by physical nuisance coordinates. Zero delta leaves a box."""
from fisher import I,audit,at,ab,mm,mid,tr,np,up
from scipy.optimize import minimize

def certify(F,x,z,lo,hi,d,A,box=None):
    # Strong-convexity lower model plus a feasible box normal.
    m=audit(F)[0]
    if not np.isfinite(z).all() or np.any(z[:d]!=0) or np.any(z<lo) or np.any(z>hi):
        raise ValueError("primal feasibility")
    diff=I(z[:,None])-(I(x[:,None]) if box is None else box)
    g=mm(F,diff)
    value=mm(tr(diff),g)/2
    r=ab(g).ravel().copy()
    for i in range(d,len(z)):
        if z[i]==lo[i]:r[i]=max(0.,-g.l[i,0])
        if z[i]==hi[i]:r[i]=max(0.,g.h[i,0])
    e=I(r[d:])
    norm2=(e*e).sum()
    gap=(norm2/(2*m)).h.item()
    dist=float(up(np.sqrt(float((norm2/(I(m)*m)).h))))
    if not (I(dist)*dist*dist*dist*A**3).h <= 1:raise ValueError("projection unresolved")
    return dict(primal_upper=float(value.h.item()),dual_lower=float((value-gap).l.item()),
                gap_upper=gap,distance_upper=dist)

def project(F,x,lo,hi,d,A,box=None):
    H=mid(F)
    def fun(y):
        h=np.r_[np.zeros(d),y]-x
        return h@H@h/2,(H@h)[d:]
    ans=minimize(fun,x[d:],jac=True,bounds=list(zip(lo[d:],hi[d:])),method='L-BFGS-B',
                 options=dict(gtol=1e-13,ftol=1e-15,maxiter=20000))
    z=np.r_[np.zeros(d),ans.x]
    return z,certify(F,x,z,lo,hi,d,A,box)
