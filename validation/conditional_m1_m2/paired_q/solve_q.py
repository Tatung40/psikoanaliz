"""Interval elimination and quadratic certificate for the paired research screen."""
from fisher import I, at, ab, tr, mm, audit, mid, sym, up, down, np
def norm(x):
    e=I(ab(x).ravel())
    return float(up(np.sqrt((e*e).sum().h)))
def rad(x):return norm(x-mid(x))
def project(A,B):
    # Bound each row of the error via approximate dual solves. No inverse intervals.
    m=audit(A)[0]
    X=I(np.linalg.solve(mid(A),mid(B)))
    R=B-mm(A,X)
    # For any h, e_i' h = v_i' A h + (e_i-A v_i)'h.
    # Here h is the error of a nuisance column. ||h|| <= ||R_j||/m.
    E=np.eye(len(A.l))
    V=I(np.linalg.solve(mid(A),E))
    U=I(E)-mm(A,V)
    col=lambda M:I(np.array([norm(at(M,np.s_[:,i])) for i in range(M.l.shape[1])]))
    correction=mm(tr(V),R)
    err=at(col(U),np.s_[:,None])*at(col(R),np.s_[None,:])/m
    return X+correction+sym(err.h)
def certificate(Z,C):
    assert Z.l.shape==(4,1) and C.l.shape==(4,4)
    assert np.all(C.l<=C.h.T)
    m,_,_,cond=audit(C)
    x=I(np.linalg.solve(mid(C),mid(Z)))
    Cx=mm(C,x)
    r=Z-Cx
    base=mm(tr(x),2*Z-Cx)
    gap=I(norm(r))*norm(r)/m
    q=I(base.l.item(),(base+gap).h.item())
    assert q.l>0 and q.h<128
    tail=lambda t:(-t/2).exp()*(1+t/2)
    p=I(tail(I(q.h)).l,tail(I(q.l)).h)
    return dict(Q=q.pair(),tail=p.pair(),lower=m,cond=cond,residual=norm(r),gap=float(gap.h))
