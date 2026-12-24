"""Simultaneous interval derivative contractions for the archived observed likelihood."""
from python_audit import I, up, down, np, cost
from decimal import Decimal
import json
eps=2.**-58
def at(x,i):return I(x.l[i],x.h[i])
def stack(xs):return I(np.stack([x.l for x in xs]),np.stack([x.h for x in xs]))
def tr(x):return I(x.l.T,x.h.T)
def sym(x):return I(-x,x)
def ab(x):return np.maximum(abs(x.l),abs(x.h))
def pad(x):return up(abs(x)*2**-40+1e-290)
def red(v):
    # Last axis, positive or signed, at most 2048 terms
    assert v.l.shape[-1]<=2048
    r=pad(ab(v).sum(axis=-1))
    return I(down(v.l.sum(axis=-1)-r),up(v.h.sum(axis=-1)+r))
def mask(M,v):
    assert M.shape[-1]<=2048 and M.min()>=0
    r=pad(M@ab(v))
    return I(down(M@v.l-r),up(M@v.h+r))
def logI(v):
    assert v.l.min()>0
    return I(down(np.array([float(Decimal(float(x)).ln().next_minus()) for x in v.l])),
             up(np.array([float(Decimal(float(x)).ln().next_plus()) for x in v.h])))
def unpack(row,g):
    z=np.fromfile(f'pt{row}_{g}.bin','<f8')
    return z[:2],z[2:50].reshape(12,4),z[50:].reshape(-1,13)
def group(row,g):
    (mu,v),pars,data=unpack(row,g)
    K=3 if row<76 else 4
    f=data[:,0];y=data[:,1:];N=12*K+2
    sd=I(down(np.sqrt(v)),up(np.sqrt(v)))
    z=I(np.arange(-288,289))/24
    x=sd*z+mu
    w=(-z*z/4).exp()
    W=w*w*I(.3989422804014326,.3989422804014328)/24
    factors=[];D=[];H={}
    for i,(aa,bb,gg,uu) in enumerate(pars):
        a,b,c,u=map(I,(aa,bb,gg,uu))
        t=x-b;L=1/(1+(-a*t).exp());F=1/(1+(a*t).exp())
        A=L*F;B=A*(u-c)
        fac=[(1-c)*F+(1-u)*L,c*F+u*L]
        W=W*at(stack(fac),y[:,i].astype(int))
        factors.append(fac)
        der=[B*t,-a*B,F,-L][:K]
        rat=lambda d:stack([-d/fac[0],d/fac[1]])
        D.extend(map(rat,der))
        for j in range(2):
            for k in range(j,K):
                e=[t,-a][j]
                if k<2:dd=B*((1-2*L)*e*[t,-a][k]-int(j!=k))
                else:dd=-A*e
                H[i*K+j,i*K+k]=rat(dd)
    # Differentiate the normal density at fixed theta, then change variables.
    D.extend([stack([z/sd]),stack([(z*z-1)/sd])])
    H[N-2,N-2]=stack([(z*z-1)/v])
    H[N-2,N-1]=stack([z*(z*z-3)/v])
    H[N-1,N-1]=stack([((z*z-5)*z*z+2)/v])
    p=red(W)+sym(eps)
    assert p.l.min()>0
    ll=red(logI(p)*f);gap=red((logI(I(f)/sum(f))-logI(p))*f)
    Z=np.c_[np.stack([1-y,y],axis=2).reshape(len(f),24),np.ones(len(f))]
    def ids(i):return [24] if i>=12 else [2*i,2*i+1]
    count=I(f)/p
    T=W*at(count,(slice(None),None))
    coef=mask(Z.T,T)
    moments=[mask((Z[:,ids(i)].T[:,None,:]*Z.T).reshape(-1,len(f)),T) for i in range(12)]
    scores=[]
    for i,d in enumerate(D):
        ind=ids(i//K)
        val=red(W*at(d,y[:,i//K].astype(int))) if len(ind)>1 else red(W*at(d,0))
        scores.append((val+sym(eps))/p)
    S=stack(scores)
    score=red(S*f)
    outer=stack([red(S*(at(S,j)*f)) for j in range(N)])
    info=I(outer.l.copy(),outer.h.copy())
    err=red(count*sym(eps))
    for i in range(N):
        for j in range(i,N):
            ii=i//K;jj=j//K
            if (i,j) in H:
                t=red(at(coef,ids(ii))*H[i,j]).sum()
            elif ii==jj:t=I(0)
            else:
                ix=[a*25+b for a in range(2) for b in ids(jj)]
                prod=at(D[i],(slice(None),None,slice(None)))*D[j]
                t=red(at(moments[ii],ix)*I(prod.l.reshape(len(ix),-1),prod.h.reshape(len(ix),-1))).sum()
            val=at(outer,(i,j))-t+err
            info.l[i,j]=info.l[j,i]=val.l
            info.h[i,j]=info.h[j,i]=val.h
    return ll,gap,score,info

def chart(K,g):
    # First four = M3 F0(a,b) F1(a,b) differences. Then genuine faces.
    p=4+12*(K-2);n=p+32
    B=np.zeros((12*K+2,n))
    for j in range(12):
        base=p+2*j if j!=6 or not g else p+24+2*(g-1)
        for k in range(2):
            B[j*K+k,base+k]=1
            if j==2 and g:B[j*K+k,2*(g-1)+k]=1
        for k in range(K-2):B[j*K+k+2,4+j*(K-2)+k]=1
    if g:B[-2:,p+28+2*(g-1):p+28+2*g]=np.eye(2)
    return B

def combine(row):
    K=3 if row<76 else 4
    s=h=ll=gap=I(0)
    for g in range(3):
        a,b,G,J=group(row,g)
        M=chart(K,g).T
        ll=ll+a;gap=gap+b
        s=s+mask(M,G);h=h+mask(M,tr(mask(M,J)))
    return ll,gap,s/2000,h/2000

if __name__=='__main__':
    for row in (45,44,77,76):
        l,d,s,h=combine(row)
        np.savez(f'jet{row}.npz',ll=l.pair(),gap=d.pair(),s=[s.l,s.h],h=[h.l,h.h])
        print(row,l.pair(),d.pair(),np.linalg.eigvalsh(h.l)[0],np.linalg.norm(h.h-h.l),cost(),flush=True)
