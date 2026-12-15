"""Isolated crossed REML candidate. Missing coordinates are absent rows."""
import hashlib
import numpy as np
import pandas as pd
from scipy.linalg import qr, cho_solve
from scipy.optimize import minimize

def _spd(a):
    L=np.linalg.cholesky(a)
    t=np.linalg.solve(L,np.eye(len(a)))
    return 2*np.log(np.diag(L)).sum(), t.T@t

def _sparse(Y):
    n,j,d=Y.shape
    m=n*j
    i,k=np.where(np.isnan(Y.reshape(m,d)))
    # Only missing-by-missing entries of the event projectors.
    p=(i[:,None]//j==i//j)/j-1/m
    f=(i[:,None]%j==i%j)/n-1/m
    H=np.array([p,f,(i[:,None]==i)-p-f-1/m])
    w=np.eye(d)[k]
    def project(y):
        g=y.mean((0,1))
        u=y.mean(1,keepdims=True)-g
        v=y.mean(0,keepdims=True)-g
        return np.stack(np.broadcast_arrays(u,v,y-g-u-v)).reshape(3,m,d)
    Z=project(np.nan_to_num(Y-np.nanmean(Y,axis=(0,1))))
    T=Z.transpose(0,2,1)@Z
    df=np.array([n-1,j-1,(n-1)*(j-1)])
    def evaluate(C,update=False):
        U,F,E=C
        if not np.isfinite(C).all() or not np.allclose(C,C.transpose(0,2,1),rtol=0,atol=1e-12):
            raise ValueError("invalid covariance")
        for a in C:
            if np.linalg.eigvalsh(a)[0]<-1e-10*np.abs(a).max():
                raise ValueError("outside PSD cone")
        # U,F may be singular. E must support the full-grid contrasts.
        ld,B=zip(*(_spd(a) for a in (E+j*U,E+n*F,E)))
        B=np.array(B)
        K=(H*B[:,k[:,None],k]).sum(0)
        det,Q=_spd(K)
        b=np.einsum('hmk,hmk->m',Z[:,i,:],B[:,k,:])
        r=Q@b
        t=(m*d-len(i)-d)*np.log(2*np.pi)+d*np.log(m)+df@ld+det
        obj=.5*(t+(T*B).sum()-b@r)
        # Conditional second moments from the missing block. Differentiate
        # under the integral, including conditional uncertainty H * Q.
        z=w*r[:,None]
        A=Z[:,i,:].transpose(0,2,1)@z
        M=T-A-A.transpose(0,2,1)+z.T@H@z+w.T@(H*Q)@w
        M=(M+M.transpose(0,2,1))/2
        if update:
            P,L,R=M/df[:,None,None]
            return obj,np.array([(P-R)/j,(L-R)/n,R])
        G=.5*(df[:,None,None]*B-B@M@B)
        return obj,np.array([j*G[0],n*G[1],G.sum(0)])
    return evaluate


def _design(data,person,facet,dimension,score):
    names=[person,facet,dimension,score]
    if len(set(names))!=4 or not data.columns.is_unique or not set(names)<=set(data):
        raise ValueError("invalid roles")
    f=data[names]
    if f.isna().any().any() or f.duplicated(names[:3]).any():
        raise ValueError("supply one row per observed coordinate")
    p,P=pd.factorize(f[person],sort=False)
    i,I=pd.factorize(f[facet],sort=False)
    a,A=pd.factorize(f[dimension],sort=False)
    n,j,d=len(P),len(I),len(A)
    labels=list(map(str,A))
    if min(n,j)<2 or not 2<=d<=5 or len(set(labels))!=d or any(not t.strip() for t in labels):
        raise ValueError("levels or dimension labels")
    y=f[score].to_numpy(float)
    if not np.isfinite(y).all() or len(y)>256:
        raise ValueError("invalid scores or isolated adapter size limit")
    X=np.eye(d)[a]
    H=np.stack([p[:,None]==p,i[:,None]==i,(p*j+i)[:,None]==p*j+i]).astype(float)
    # Within a dimension pair, centering removes each dimension intercept.
    # Different symmetric pairs have disjoint support on the residual space.
    for b in range(d):
        for c in range(b+1):
            h=H[:,a==b,:][:,:,a==c]
            h=h-h.mean(1,keepdims=True)
            h=h-h.mean(2,keepdims=True)
            if np.linalg.matrix_rank(h.reshape(3,-1),tol=1e-10)!=3:
                raise ValueError("aliased covariance directions")
    Y=np.full((n,j,d),np.nan)
    Y[p,i,a]=y
    return Y,labels,(a,H,X,y)

def _observed(a,H,X,y):
    Q=qr(X,mode="full")[0][:,X.shape[1]:]
    z=Q.T@y
    constant=(len(z)*np.log(2*np.pi)+np.log(X.sum(0)).sum())/2
    def evaluate(C):
        if not np.isfinite(C).all() or (np.linalg.eigvalsh(C)[:,0]<-1e-10*np.abs(C).max((1,2))).any():
            raise ValueError("invalid covariance")
        V=(H*C[:,a[:,None],a]).sum(0)
        R=Q.T@V@Q
        if np.linalg.matrix_rank(R)<len(R):
            raise ValueError("singular contrast law")
        L=np.linalg.cholesky(R)
        W=cho_solve((L,True),np.eye(len(z)))
        u=W@z
        P=Q@(W-np.outer(u,u))@Q.T
        G=.5*(X.T@(H*P)@X)
        return float(constant+np.log(np.diag(L)).sum()+.5*z@u),(G+G.transpose(0,2,1))/2
    return evaluate

def _kkt(C,G):
    if not np.isfinite(C).all() or not np.isfinite(G).all():
        raise ValueError("nonfinite output")
    if (np.linalg.eigvalsh(C)[:,0]<-1e-10*np.abs(C).max((1,2))).any():
        raise ValueError("primal feasibility")
    if np.linalg.eigvalsh(G).min() < -1e-10 or np.max(abs(G@C))>1e-10:
        raise ValueError("dual feasibility or complementarity")
    if np.linalg.eigvalsh(C+G).min()<=1e-10:
        raise ValueError("no strict complementarity")

def _chart(L,G):
    """Infer a trial rank from the dual. Pivoted QR supplies an independent row set."""
    d=L.shape[1]
    parts=[]
    for l,g in zip(L,G):
        r=d-int(np.sum(np.linalg.eigvalsh(g)>1e-4))
        basis,_,perm=qr(l.T,pivoting=True)
        mask=np.tri(d,r,dtype=bool)
        parts.append((perm,mask,(l[perm]@basis[:,:r])[mask]))
    def unpack(x):
        pos=0
        factors=[]
        for perm,mask,piece in parts:
            a=np.zeros(mask.shape)
            a[mask]=x[pos:pos+len(piece)]
            factors.append(a[np.argsort(perm)])
            pos+=len(piece)
        return factors,np.stack([a@a.T for a in factors])
    def pullback(factors,grad):
        return np.concatenate([(2*g@a)[perm][mask] for a,g,(perm,mask,_) in zip(factors,grad,parts)])
    return (np.concatenate([x for _,_,x in parts]),unpack,pullback,
            [p[:m.shape[1]].tolist() for p,m,_ in parts])

def _solve(ev,start):
    def full(x):
        L=x.reshape(start.shape)
        obj,g=ev(L@L.transpose(0,2,1))
        return obj,(2*g@L).ravel()
    init=minimize(full,np.linalg.cholesky(start).ravel(),jac=True,method="BFGS",
                  options={"gtol":1e-7,"maxiter":300})
    if not np.isfinite(init.fun) or np.max(abs(init.jac))>1e-5:
        raise ValueError("initializer unresolved")
    L=init.x.reshape(start.shape)
    x,unpack,back,pivots=_chart(L,ev(L@L.transpose(0,2,1))[1])
    def fg(t):
        F,C=unpack(t)
        v,g=ev(C)
        return v,back(F,g)
    if not x.size:
        raise ValueError("all components zero")
    for _ in range(10):
        v,g=fg(x)
        h=1e-5
        J=np.column_stack([(fg(x+h*u)[1]-fg(x-h*u)[1])/(2*h) for u in np.eye(len(x))])
        np.linalg.cholesky((J+J.T)/2)
        if np.max(abs(g))<1e-11:
            break
        step=np.linalg.solve(J,g)
        for b in range(24):
            t=x-step*2.**(-b)
            val,s=fg(t)
            if val<=v+1e-10 and np.linalg.norm(s)<np.linalg.norm(g):
                x=t
                break
        else:
            raise ValueError("no improvement")
    else:
        raise ValueError("rank chart unresolved")
    F,C=unpack(x)
    if any(np.linalg.matrix_rank(c,tol=1e-10)!=len(p) for c,p in zip(C,pivots)):
        raise ValueError("rank mismatch")
    v,G=ev(C)
    _kkt(C,G)
    return C,v,G,dict(path="observed",pivots=pivots,initializer_code=int(init.status),
                      free_score=float(np.max(abs(g))))

def _fit(Y,obs):
    n,j,d=Y.shape
    initial=np.tile(np.eye(d),(3,1,1))
    q=int(np.isnan(Y).sum())
    if 0<q<=Y.size//4:
        ev=_sparse(Y)
        C=initial.copy()
        prev=np.inf
        for it in range(200):
            value,T=ev(C,True)
            if value>prev+1e-10:
                raise ValueError("nonmonotone EM")
            if np.linalg.eigvalsh(T).min()<=1e-10:
                break
            if np.max(abs(C-T))<1e-12:
                value,G=ev(C)
                if np.max(abs(G))>=1e-8:
                    raise ValueError("nonstationary EM")
                # Compare independent paths at the result and require local curvature.
                dense=_observed(*obs)
                v,g=dense(C)
                if not np.allclose(v,value,atol=1e-10,rtol=1e-10) or not np.allclose(g,G,atol=1e-10,rtol=1e-10):
                    raise ValueError("sparse/dense disagreement")
                B=[]
                for k in range(3):
                    for b in range(d):
                        for c in range(b+1):
                            delta=np.zeros_like(C)
                            delta[k,b,c]=delta[k,c,b]=1
                            B.append(delta)
                B=np.array(B)
                h=1e-5
                J=np.array([(ev(C+h*u)[1]-ev(C-h*u)[1])/(2*h) for u in B])
                np.linalg.cholesky(np.einsum("ijkl,mjkl->im",J,B))
                return C,value,G,dict(path="sparse",iterations=it+1,free_score=float(np.max(abs(G))))
            C,prev=T,value
    return _solve(_observed(*obs),initial)

def multivariate(data,person,facet,dimension,score):
    """Matrix-only candidate. Intentionally excludes downstream D-study outputs."""
    Y,labels,obs=_design(data,person,facet,dimension,score)
    C,v,G,diag=_fit(Y,obs)
    if not np.isfinite(v) or not np.isfinite(C).all():
        raise ValueError("nonfinite estimate")
    n,j,d=Y.shape
    return dict(matrices=dict(zip(("universe","facet","residual"),C)),
                dimensions=labels,counts={"p":n,"i":j},status="EXPERIMENTAL",
                settings=dict(person=person,facet=facet,dimension=dimension,score=score,
                              engine="crossed multivariate REML",missing=int(np.isnan(Y).sum()),
                              input_sha256=hashlib.sha256(data.to_csv(index=True).encode()).hexdigest(),
                              scope="Observed covariance estimates only. No CI or D-study certification."),
                diagnostics=dict(diag,nll=float(v),dual_min=float(np.linalg.eigvalsh(G).min()),
                                 complementarity=float(np.max(abs(G@C)))))

# tamper
