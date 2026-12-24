"""From conditional_m1_m2 with PYTHONPATH=. and the paired screen unpacked."""
import hashlib, sys
from pathlib import Path
sys.path.insert(0,'paired_q')
from geometry import point,mat,InformationSession
from archive_jet import I,up,at,ab,stack,tr,sym,red,np,json
from loc import dot

here=Path(__file__).parent
root=Path('paired_q/screen')
ledger=(root/'attempts.jsonl').read_bytes()
assert hashlib.sha256(ledger).hexdigest()=='0177592e0b7dd33c168e9caaad4502f78aea336266598daa8cef631320268d20'
rows=list(map(json.loads,ledger.splitlines()))

def signs():
    def normal(x,l,h,s):
        return max(0,s) if x==l else min(0,s) if x==h else s
    assert [normal(x,0,1,s) for x,s in [(0,-1),(0,1),(1,1),(1,-1),(.5,-1)]]==[0,1,0,-1,-1]
    # a=2, theta=b, g=0, u=1. Order a,b,g,u,mu,sd with z=-1.
    L=.5
    assert [0,-2*L*(1-L),1-L,L,2*L*(1-L),-2*L*(1-L)]==[0,-.5,.5,.5,.5,-.5]
    # Upper wall, scalar ell' = .002 - (a-5), a in [4.99,5].
    assert (I(.002)-(I(4.99,5)-5)).l>1e-5 and normal(5,.1,5,.002)==0

def prod(A,B,mul=lambda x,y:x*y):
    p,q,s=A; a,b,c=B
    return mul(p,a),mul(q,a)+mul(p,b),mul(s,a)+2*mul(q,b)+mul(p,c)

def exp(x):
    if np.max(ab(x))>64:
        t=exp(x/2)
        return t*t
    return I(I(x.l).exp().l,I(x.h).exp().h)

def ray(X,V,Y,r,g,common=None):
    k=32
    z=I(np.arange(-14*k,14*k+1))/k
    h=(-z*z/4).exp()
    w=h*h*I(.3989422804014326,.3989422804014328)/k
    err=2.**-84
    if common is not None:
        z,lw=map(I,common)
        w=exp(lw/8)
        for _ in range(3):w=w*w
        err=0
    B=I(X)+sym(r)
    mu,sd=(at(B,-2),at(B,-1)) if g else (I(0),I(1))
    assert ab(mu)<=1 and 0<sd.l<=sd.h<=1.5
    halves=[]
    for start in (0,6):
        A=(I(1),I(0),I(0))
        for j in range(6):
            i=3*(start+j)
            a,b,c=[at(B,i+t) for t in range(3)]
            assert 0<a.l<=a.h<=2 and ab(b)<=2 and 0<=X[i+2]<=.5
            c=I(max(0,c.l),min(.5,c.h))
            va,vb,vc=map(I,V[i:i+3])
            x=mu+sd*z-b; dx=I(V[-2])+z*V[-1]-vb
            e=a*x; e1=va*x+a*dx; e2=2*va*dx
            L=1/(1+exp(-e)); F=1/(1+exp(e))
            D=L*F*e1
            D2=L*F*((1-2*L)*e1*e1+e2)
            yes=I((I(c.l)+(1-I(c.l))*L).l,(I(c.h)+(1-I(c.h))*L).h)
            no=(1-c)*F
            mask=(np.arange(64)>>j)&1
            sign=(2*mask[:,None]-1)
            A=prod(A,(at(stack([no,yes]),mask),(vc*F+(1-c)*D)*sign,
                      ((1-c)*D2-2*vc*D)*sign))
        halves.append(A)
    ix=tuple(Y[:,i:i+6]@(1<<np.arange(6)) for i in (0,6))
    p,d,f=[at(t,ix)+sym(err) for t in prod(*halves,lambda x,y:dot(x*w,tr(y)))]
    return red((d/p)*(d/p)-f/p)

def check(tag,common=None):
    data=np.stack([np.fromfile(root/(tag+'.replay'+str(j)),'<i4') for j in (1,2,3)])
    Y=(data[:,:,None]>>np.arange(11,-1,-1))&1
    assert hashlib.sha256(Y.astype('u1').tobytes()).hexdigest()==next(b['sha256'] for b in rows if b['id']==tag and b['event']=='replay')
    d,=[a['details'] for a in rows if a['event']=='candidate' and a['id']==tag and a['role']=='H1']
    p=point(3,Y[:,:300],d['projected']['coefficients'],'H1')
    T,_=mat(p)
    assert np.array_equal(p.x,T@d['z']) and d['z'][:4]==[0]*4 and len(p.x)==48
    H=InformationSession('curv'+tag).information(p,'common')[1]
    v=np.linalg.eigh(H)[1][:,0]
    assert 0<max(abs(v))<=1
    r=d['projection']['distance_upper']
    total=I(0)
    for g,idx in enumerate(p.maps):
        M=T[idx,4:]
        assert np.array_equal(M@M.T,np.eye(len(idx)))
        X=p.x[idx]; V=v[idx]
        if not g:X=np.r_[X,0,1];V=np.r_[V,0,0]
        y=Y[g,:300]
        if common is None:np.r_[X,V,r,y.ravel()].astype('<f8').tofile(here/(tag+str(g)+'.bin'))
        else:assert np.array_equal(np.r_[X,V,r,y.ravel()],np.fromfile(here/(tag+str(g)+'.bin'),'<f8'))
        total+=ray(X,V,y,r,g,common)
    return dict(id=tag,radius=r,box=total.pair())

if __name__=='__main__':
    signs()
    results=[check(t) for t in ['3-2','3-3']]
    print(json.dumps(results))
