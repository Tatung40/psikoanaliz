"""Physical neighborhood certificates. Exact-center score and Hessian are retained inputs."""
from local_metric import *
from functools import lru_cache
from fisher import mm

@lru_cache(None)
def patterns(row,g):
    par,co,y=unpack(row,g)
    i=y[:,1:].astype(int)
    return par,co,y[:,0],i[:,:6]@(1<<np.arange(6)),i[:,6:]@(1<<np.arange(6))

def take(X,index):return at(X,index)
def wide(X):
    c=mid(X)
    return c,up(np.maximum(c-X.l,X.h-c))
def dot(A,B):
    a,r=wide(A);b,s=wide(B)
    v=a@b
    e=r@ab(B)+abs(a)@s
    return I(v)+sym(up(e+(e+ab(A)@ab(B))*2**-38+1e-270))
def flat(x):
    return I(x.l.reshape(-1,x.l.shape[-1]),x.h.reshape(-1,x.h.shape[-1]))
def red2(x):return red(red(x))

def groupH(row,g,K,box,score=False):
    (mu,var),co,f,ia,ib=patterns(row,g)
    sd=I(down(np.sqrt(var)),up(np.sqrt(var)))+at(box,-1)
    mu=I(mu)+at(box,-2)
    assert sd.l>.85 and sd.h<1.2 and ab(mu)<.6
    z=I(np.arange(-288,289))/24
    x=sd*z+mu
    w=(-z*z/4).exp()
    w=w*w*I(.3989422804014326,.3989422804014328)/24
    def half(offset):
        P=[];D=[];H={}
        for i in range(6):
            j=i+offset
            a,b,c,u=map(I,co[j])
            a=a+at(box,K*j);b=b+at(box,K*j+1)
            c=c+at(box,K*j+2)
            c=I(max(0,c.l),c.h)
            if K==4:
                u=u-at(box,K*j+3)
                u=I(u.l,min(1,u.h))
            assert a.l>.1 and a.h<3.1 and ab(b)<2.1 and c.h<.5 and u.l>.5
            r=x-b
            L=1/(1+(-a*r).exp());F=1/(1+(a*r).exp())
            yes=c+(u-c)*L
            no=(1-u)+(u-c)*F
            # exact monotonicity in c,u,L (or reverse in c,u)
            yy=I(c.l)+(I(u.l)-c.l)*at(L,slice(None))
            yh=I(c.h)+(I(u.h)-c.h)*L
            ql=(1-I(u.h))+(I(u.h)-c.h)*F
            qh=(1-I(u.l))+(I(u.l)-c.l)*F
            bit=(np.arange(64)>>i)&1
            P.append(at(stack([I(ql.l,qh.h),I(yy.l,yh.h)]),bit))
            A=L*F;B=A*(u-c);sign=2*bit[:,None]-1
            D.append([t*sign for t in [B*r,-a*B,F,-L][:K]])
            for h in range(2):
                for k in range(h,K):
                    dd=B*((1-2*L)*[r,-a][h]*[r,-a][k]-int(h!=k)) if k<2 else -A*[r,-a][h]
                    H[i*K+h,i*K+k]=dd*sign
        def prod(skip):
            y=I(1)
            for i,p in enumerate(P):
                if i not in skip:y=y*p
            return y
        U=[]
        for i in range(6):
            rem=prod([i])
            U.extend(rem*t for t in D[i])
        return prod([]),stack(U),D,H,prod
    A,U,DA,HA,pa=half(0);B,V,DB,HB,pb=half(6)
    def val(a,b):
        return dot(a*w,tr(b))
    p=at(val(A,B),(ia,ib))+sym(eps)
    assert p.l.min()>0
    m=6*K
    def first(U,B,l,r):
        Z=val(flat(U),B)
        return at(Z,(np.arange(m)[:,None]*64+l,r))
    latent=[z/sd,(z*z-1)/sd]
    hlat=[[(z*z-1)/(sd*sd),z*(z*z-3)/(sd*sd)],[None,((z*z-5)*z*z+2)/(sd*sd)]]
    d=[first(U,B,ia,ib),first(V,A,ib,ia),stack([at(val(A*t,B),(ia,ib)) for t in latent])]
    S=(I(np.vstack([i.l for i in d]),np.vstack([i.h for i in d]))+sym(eps))/p
    if score:return red(logI(p)*f),red(S*f)
    outer=dot(S*f,tr(S))
    C=I(np.zeros((64,64)),np.zeros((64,64)))
    count=I(f)/p
    C.l[ia,ib]=count.l;C.h[ia,ib]=count.h
    assert len(np.unique(ia*64+ib))==len(f)
    Q=I(np.zeros_like(outer.l),np.zeros_like(outer.h))
    def put(i,j,t):
        Q.l[i,j]=t.l;Q.h[i,j]=t.h
        Q.l[j,i]=t.l.T;Q.h[j,i]=t.h.T
    def contract(G,D,H,prod,U,X,offset):
        M=dot(G,X)*w
        for i in range(6):
            for j in range(i,6):
                rem=M*prod([i,j])
                if i==j:
                    for h in range(2):
                        for k in range(h,K):
                            put(offset+i*K+h,offset+i*K+k,red2(rem*H[i*K+h,i*K+k]))
                else:
                    a=flat(stack(D[i])*rem);b=flat(stack(D[j]))
                    put(slice(offset+i*K,offset+i*K+K),slice(offset+j*K,offset+j*K+K),longdot(a,b))
        for j,t in enumerate(latent):
            put(slice(offset,offset+m),2*m+j,red2(U*(M*t)))
    def longdot(a,b):
        # Sum over 64 x 577 entries. Guard exceeds gamma_73856.
        a=I(a.l.reshape(-1,64*577),a.h.reshape(-1,64*577));b=I(b.l.reshape(-1,64*577),b.h.reshape(-1,64*577))
        x,r=wide(a);y,s=wide(b)
        e=r@ab(b).T+abs(x)@s.T
        return I(x@y.T)+sym(up(e+(e+ab(a)@ab(b).T)*2**-35+1e-270))
    contract(C,DA,HA,pa,U,B,0)
    contract(tr(C),DB,HB,pb,V,A,m)
    Z=dot(C,V)
    put(slice(0,m),slice(m,2*m),longdot(flat(U),flat(Z*w)))
    for i in range(2):
        for j in range(i,2):
            put(2*m+i,2*m+j,red2(dot(C,B)*A*w*hlat[i][j]))
    return outer-Q+red(count*sym(eps))

def enclose(row,k,M,box):
    Z=I(0)
    for g in range(3):
        G=M@chart(k,g).T
        assert G.min()>=0 and np.max(G.sum(axis=0))<=1
        D=groupH(row,g,k,mask(G.T,box))
        Z=Z+mask(G,tr(mask(G,D)))
    return Z/2000

def radius(U):
    A=ab(U);v=np.abs(np.linalg.eigh(A)[1][:,-1])+1e-10
    return float(up(red(I(A)*v).h/v).max())
def change(T,A):
    c,r=wide(A)
    # |T (A-c) T'| <= |T| r |T|'
    return mul(T,tr(mul(T,I(c))))+sym(mask(abs(T),tr(mask(abs(T),I(r)))).h)
def initial(row):
    k,M,s,H,T,err,r,R,b,j=geom(row)
    A=enclose(row,k,M,sym(b))
    delta=radius(change(T,A)-np.eye(len(T)))
    print(row,delta,r,R,b.max(),cost(),flush=True)
    np.savez(f'box{row}.npz',l=A.l,h=A.h)
if __name__=='__main__':
    for row in jets:initial(row)
