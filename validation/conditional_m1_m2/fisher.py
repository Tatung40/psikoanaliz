"""Complete alphabet. Fixed-theta derivatives and interval matrix products."""
from archive_cert import mid, spectral
from archive_jet import I,at,tr,ab,up,down,sym,mask,stack,unpack,chart,cost,np,json

def mm(a,b):
    # split products at left endpoints, with outward BLAS error
    assert a.l.shape[-1]<=4096
    e=up(a.h-a.l)@ab(b)+abs(a.l)@up(b.h-b.l)
    err=up(e+(e+ab(a)@ab(b))*2**-38+1e-280)
    return I(a.l@b.l)+sym(err)

def group(row,g):
    (mu,var),co,data=unpack(row,g)
    K=3 if row<76 else 4
    v=I(down(np.sqrt(var)),up(np.sqrt(var)))
    z=I(np.arange(-288,289))/24
    half=(-z*z/4).exp()
    w=half*half*I(.3989422804014326,.3989422804014328)/24
    theta=v*z+mu
    def block(offset):
        # Paired response products and leave-one-out derivatives
        slots=[];ders=[]
        for i in range(6):
            a,b,c,u=map(I,co[offset+i])
            r=theta-b
            L=1/(1+(-a*r).exp());F=1/(1+(a*r).exp())
            d=(u-c)*L*F
            bit=(np.arange(64)>>i)&1
            slots.append(at(stack([(1-c)*F+(1-u)*L,c*F+u*L]),bit))
            ders.append([t*(2*bit[:,None]-1) for t in [d*r,-d*a,F,-L][:K]])
        def prod(skip):
            x=I(1)
            for i,f in enumerate(slots):
                if i!=skip:x=x*f
            return x
        jets=[]
        for i in range(6):
            rem=prod(i)
            jets.extend(rem*t for t in ders[i])
        return prod(-1),jets
    A,U=block(0);B,V=block(6)
    def integ(x,y):
        r=mm(x*w,tr(y))+sym(2.**-58)
        return I(r.l.ravel(),r.h.ravel())
    P=integ(A,B)
    D=stack([integ(x,B) for x in U]+[integ(A,x) for x in V]+
            [integ(A*z/v,B),integ(A*(z*z-1)/v,B)])
    assert len(P.l)==4096 and P.l.min()>0
    mass=P.sum()
    total=mm(D,I(np.ones((4096,1))))
    assert mass.l<=1<=mass.h and (total.l<=0).all() and (total.h>=0).all()
    u=mm(D/P,tr(D))
    M=chart(K,g).T
    return mask(M,tr(mask(M,u))),float(P.l.min()),len(data)

def audit(A):
    lo,hi,top=spectral(A)
    assert lo>0 and up(top/lo)<=1e8
    return [lo,hi,top,float(up(top/lo))]

def run(row):
    N=48 if row<76 else 60;p=N-32
    J=I(0);mins=[]
    for g,n in enumerate([3,1,1]):
        V,l,patterns=group(row,g)
        J=J+V*n/5
        mins.append(l)
    B=at(J,np.s_[:p,p:]);C=at(J,np.s_[p:,p:])
    ci=audit(C)
    W=np.linalg.solve(mid(C),mid(B).T).T
    T=I(np.c_[np.eye(p),-W])
    R=mm(I(W),C)-B
    E=I(ab(R).ravel())
    corr=((E*E).sum()/ci[0]).h
    S=mm(mm(T,J),tr(T))+sym(corr)
    np.savez(f'fisher{row}.npz',J=[J.l,J.h],S=[S.l,S.h])
    return dict(row=row,dims=[N,p,32],pmin=mins,full=audit(J),profiled=audit(S),
                nuisance=ci,correction=float(corr),cumulative=cost())

if __name__=='__main__':
    for row in (45,77,44,76):
        print(json.dumps(run(row)),flush=True)
