"""Two crossed random factors, dimension intercepts, one measurement per coordinate."""
import json, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import resource
from core.generalizability_advanced import multivariate

def spd(a):
    L=np.linalg.cholesky(a)
    t=np.linalg.solve(L,np.eye(len(a)))
    return 2*np.log(np.diag(L)).sum(), t.T@t

def setup(Y):
    n,j,d=Y.shape
    assert min(n,j)>=2 and not np.isinf(Y).any()
    m=n*j
    i,k=np.where(np.isnan(Y.reshape(m,d)))
    assert len(i)>0 and np.all(np.isfinite(Y).sum((0,1))>0)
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
        ld,B=zip(*(spd(a) for a in (E+j*U,E+n*F,E)))
        B=np.array(B)
        K=(H*B[:,k[:,None],k]).sum(0)
        det,Q=spd(K)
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

def fit(Y):
    ev=setup(Y)
    C=np.array([[[39.,21],[21,30]],[[8.,6],[6,7]],np.eye(2)*.12])
    prev=np.inf
    for step in range(200):
        obj,nxt=ev(C,True)
        assert obj<=prev+1e-10
        if np.max(abs(C-nxt))<1e-12:
            obj,G=ev(C)
            assert np.max(abs(G))<1e-8 and np.linalg.eigvalsh(C).min()>0
            return C,obj,step+1,float(np.max(abs(G)))
        # Refuse an infeasible interior M-step, never clip eigenvalues.
        C,prev=nxt,obj
    raise RuntimeError("no stationary interior point")

root=Path(__file__).resolve().parent
ex=Path("validation/gtheory_advanced/examples")
data=pd.read_csv(ex/"multivariate.csv")
mask=set(map(tuple,pd.read_csv(ex/"reml_1.csv")[["Person","Item"]].values))
out={}
start=time.process_time()
for mode in ["event","coordinate"]:
    keep=[(p,i) in mask or (mode=="coordinate" and d=="A") for p,i,d in data[["Person","Item","Dimension"]].values]
    frame=data[keep].copy()
    t=time.perf_counter()
    try:
        multivariate(frame,"Person","Item","Dimension","Score")
    except ValueError as err:
        prod=dict(refused=True,reason=str(err))
    else:
        prod=dict(refused=False)
    prod["wall_s"]=time.perf_counter()-t
    t=time.perf_counter()
    Y=np.full((8,4,2),np.nan)
    for p,i,v,k in frame.itertuples(index=False,name=None):
        Y[p,i,"AB".index(k)]=v
    C,obj,it,score=fit(Y)
    elapsed=time.perf_counter()-t
    ev=setup(Y)
    t=time.perf_counter()
    subprocess.run(["Rscript","--vanilla",str(root/"dense.R"),mode],check=True)
    wall=time.perf_counter()-t
    R=np.loadtxt("/tmp/fit.txt").reshape(3,2,2)
    ref=np.loadtxt("/tmp/ref.txt",ndmin=2)
    gaps=[]
    for a,row in zip([R,np.array([[[4.,2],[2,1]],np.zeros((2,2)),[[2.,.2],[.2,1.]]])],ref,strict=True):
        val,g=ev(a)
        gaps.append([abs(val-row[0]),np.max(abs(g.ravel()-row[1:]))])
        np.testing.assert_allclose(val,row[0],rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(g.ravel(),row[1:],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(C,R,rtol=1e-8,atol=1e-8)
    bad=C.copy();bad[0,0,0]=-1
    try:ev(bad)
    except ValueError:pass
    else:raise AssertionError("indefinite covariance accepted")
    out[mode]=dict(production=prod,missing=int(np.isnan(Y).sum()),covariances=C.tolist(),max_R_difference=float(abs(C-R).max()),nll=obj,score=score,iterations=it,objective_gradient_gaps=gaps,fit_seconds=elapsed,R_process_seconds=wall)
out['python_cpu_seconds']=time.process_time()-start
ru=resource.getrusage(resource.RUSAGE_CHILDREN)
out['child_cpu_seconds']=ru.ru_utime+ru.ru_stime
print('REML_RESULT',json.dumps(out))
Path('/tmp/check.json').write_text(json.dumps(out,indent=2))
