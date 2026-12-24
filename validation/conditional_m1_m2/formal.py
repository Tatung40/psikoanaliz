"""Formal Taylor coefficients at the archived center only. Not certificate arithmetic."""
from local_metric import *
def coeff(row,g,k,hs):
    (mu,v),pars,y=unpack(row,g)
    # All calculations in R[t]/t^(d+1) at t=0.
    d=len(hs)
    def add(a,b):return [x+y for x,y in zip(a,b)]
    def neg(a):return [-x for x in a]
    def scalar(x):return [x]+[0.]*d
    def times(a,b):return [sum(a[i]*b[j-i] for i in range(j+1)) for j in range(d+1)]
    def inv(a):
        b=[1/a[0]]
        for j in range(1,d+1):b.append(-b[0]*sum(a[i]*b[j-i] for i in range(1,j+1)))
        return b
    def logistic(a):
        L=[1/(1+np.exp(-a[0]))]
        for j in range(1,d+1):
            b=times(L+[0.]*(d+1-j),add(scalar(1.),neg(L+[0.]*(d+1-j))))
            L.append(sum(i*a[i]*b[j-i] for i in range(1,j+1))/j)
        return L
    def var(x,j):return [x]+[u[j] for u in hs]
    z=np.arange(-288,289)/24
    sd=var(np.sqrt(v),-1)
    th=add(var(mu,-2),times(sd,scalar(z)))
    W=scalar(np.exp(-z*z/2)/(24*np.sqrt(2*np.pi)))
    f=y[:,0];D=[]
    for j,t in enumerate(pars):
        a,b,c=[var(t[h],j*k+h) for h in range(3)]
        u=add(scalar(1),neg(var(1-t[3],j*k+3))) if k==4 else scalar(1.)
        r=add(th,neg(b));eta=times(a,r)
        L=logistic(eta);F=logistic(neg(eta))
        B=times(times(L,F),add(u,neg(c)))
        yes=add(times(c,F),times(u,L))
        no=add(times(add(scalar(1),neg(c)),F),times(add(scalar(1),neg(u)),L))
        bit=y[:,j+1,None].astype(bool)
        W=times(W,[np.where(bit,s,h) for s,h in zip(yes,no)])
        D.append([times(B,r),neg(times(B,a)),F,neg(L)][:k]+[inv(yes),inv(no)])
    Q=inv([w.sum(1,keepdims=True) for w in W])
    post=times(W,Q)
    out=[]
    for j,dj in enumerate(D):
        bit=y[:,j+1]
        Y=[(f*bit)@w for w in post];N=[(f*(1-bit))@w for w in post]
        m=add(times(Y,dj[-2]),neg(times(N,dj[-1])))
        for h in dj[:-2]:out.append(times(m,h)[d].sum())
    for z0 in (z,z*z-1):out.append(times([f@w for w in post],times(scalar(z0),inv(sd)))[d].sum())
    return np.array(out)/2000
def witness(row,k,M,s,H,faces):
    face=np.ones(len(M),bool);face[faces]=False
    def linear(v):
        u=np.zeros(len(M))
        u[face]=np.linalg.solve(mid(H)[np.ix_(face,face)],v[face])
        return u
    poly=[linear(mid(s))]
    for d in (2,3):
        v=0
        for g in range(3):
            G=M@chart(k,g).T
            v=v+G@coeff(row,g,k,[G.T@a for a in poly]+[np.zeros(G.shape[1])])
        poly.append(linear(v))
    return sum(poly)
