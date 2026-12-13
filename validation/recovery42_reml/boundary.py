"""Deterministic KKT fixtures and observed-space REML. No production imports."""
import itertools, json, time, subprocess, resource
from pathlib import Path
import numpy as np
from scipy.linalg import helmert,cho_solve
from scipy.optimize import minimize

def kernels(labels):
    return np.array([(v[:,None]==v).astype(float) for v in labels])

def design(case):
    # Repeated independent incomplete blocks, with a common dimension intercept.
    if case=='forest':
        rows=np.array([[0,0],[1,0],[0,1]])
        active=2
    else:
        rows=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
        active=0
    n=len(rows)
    labels=list(rows.T)
    if case=='star':
        labels.extend(2*a+b for a,b in itertools.combinations(rows.T,2))
    labels.append(np.arange(n))
    H=kernels(labels)
    d=2*n
    reps=d+2
    X=np.tile(np.eye(2),(n,1))
    target=np.array([[[1+.1*i,.12],[.12,.9+.04*i]] for i in range(len(H))])
    u=np.array([1.,.5])
    target[active]=np.outer(u,u)
    V=sum(np.kron(h,c) for h,c in zip(H,target))
    np.linalg.cholesky(V)
    # Prescribe a normal-cone score by dualizing the incidence Gram matrix.
    dual=np.linalg.solve(np.einsum('iab,jab->ij',H,H),np.eye(len(H))[active])
    normal=np.array([-.5,1.])
    D=np.kron(np.einsum('i,ijk->jk',dual,H),np.outer(normal,normal))
    S=reps*V-X@np.linalg.solve(X.T@np.linalg.solve(V,X),X.T)-.25*V@D@V
    y=helmert(reps)[:d].T@np.linalg.cholesky(S).T
    np.testing.assert_allclose(y.T@y,S,rtol=1e-10,atol=1e-10)
    expanded=np.hstack([np.tile(v,reps)[:,None]+np.repeat(np.arange(reps)*n,n)[:,None] for v in labels])
    return expanded,y.reshape(-1,2),target,active

def observed(labels,y):
    # Complete vector per observed event. Absent events have no rows.
    n,d=y.shape
    H=kernels(labels.T)
    Q=helmert(n)
    M=Q@H@Q.T
    if np.linalg.matrix_rank(M.reshape(len(M),-1))!=len(H):
        raise ValueError("aliased components")
    z=(Q@y).ravel()
    def evaluate(C):
        if not np.isfinite(C).all() or not np.allclose(C,C.transpose(0,2,1),rtol=0,atol=1e-12):
            raise ValueError("invalid covariance")
        if (np.linalg.eigvalsh(C)[:,0]<-1e-10*np.abs(C).max((1,2))).any():
            raise ValueError("indefinite component")
        V=np.einsum('kij,kab->iajb',M,C).reshape(len(z),len(z))
        if np.linalg.matrix_rank(V)!=len(V):raise ValueError("singular error contrasts")
        L=np.linalg.cholesky(V)
        W=cho_solve((L,True),np.eye(len(z)))
        u=W@z
        val=np.log(np.diag(L)).sum()+.5*(z@u+len(z)*np.log(2*np.pi)+d*np.log(n))
        G=.5*np.einsum('kij,iajb->kab',M,(W-np.outer(u,u)).reshape(n-1,d,n-1,d))
        return val,(G+G.transpose(0,2,1))/2
    return evaluate

def solve(evaluate,count):
    # Full triangular factors first. Only an active normal score suggests a
    # rank change. Re-optimize on that face, never truncate the covariance.
    mask=np.broadcast_to(np.array([[True,False],[True,True]]),(count,2,2)).copy()
    def unpack(x):
        L=np.zeros(mask.shape)
        L[mask]=x
        return L,L@L.transpose(0,2,1)
    def fg(x):
        L,C=unpack(x)
        value,G=evaluate(C)
        return value,(2*G@L)[mask]
    start=np.tile([1.,0.,1.],count)
    res=minimize(fg,start,jac=True,method='BFGS',options={'gtol':1e-7,'maxiter':250})
    L,C=unpack(res.x)
    value,G=evaluate(C)
    if np.max(abs(res.jac))>1e-5:raise ValueError('factor search unresolved')
    for k,g in enumerate(G):
        if np.linalg.eigvalsh(g)[-1]>1e-4:
            if abs(L[k,0,0])<1e-6:raise ValueError('unsupported rank chart')
            mask[k,1,1]=False
    x=L[mask]
    # Local Newton correction of the free factor score. Check curvature.
    for it in range(10):
        value,g=fg(x)
        h=1e-5
        J=np.column_stack([(fg(x+h*v)[1]-fg(x-h*v)[1])/(2*h) for v in np.eye(len(x))])
        np.linalg.cholesky((J+J.T)/2)
        if np.max(abs(g))<1e-11:break
        delta=np.linalg.solve(J,g)
        for j in range(24):
            trial=x-delta*2.**(-j)
            v,s=fg(trial)
            if v<=value+1e-10 and np.linalg.norm(s)<np.linalg.norm(g):break
        else:raise ValueError("no feasible improvement")
        x=trial
    L,C=unpack(x)
    value,G=evaluate(C)
    comp=np.max(abs(G@C))
    assert np.linalg.eigvalsh(G).min()>=-1e-10 and comp<=1e-10
    assert np.max(abs(fg(x)[1]))<1e-10
    return C,value,G,comp,int(res.nit),it+1

def run(case):
    labels,y,target,k=design(case)
    np.savetxt('/tmp/observed.csv',np.column_stack([labels,y]),delimiter=',',fmt='%.17g')
    t=time.perf_counter()
    obj=observed(labels,y)
    C,v,G,comp,n,it=solve(obj,len(target))
    elapsed=time.perf_counter()-t
    expected=np.zeros_like(G)
    expected[k]=.125*np.outer([-.5,1.],[-.5,1.])
    np.testing.assert_allclose(G,expected,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(C,target,atol=1e-10,rtol=1e-10)
    assert np.linalg.matrix_rank(C[k],tol=1e-10)==1
    # Nonzero inward directional derivative excludes a false zero factor score.
    assert np.trace(G[k])>0
    subprocess.run(['Rscript','--vanilla',str(Path(__file__).with_name('boundary.R')),case],check=True)
    r=np.loadtxt('/tmp/dense.txt')
    ref=r[1:].reshape(-1,2,2)
    np.testing.assert_allclose(r[0],v,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(C,ref,rtol=1e-8,atol=1e-8)
    return dict(block=k,number_of_events=len(y),components=len(C),matrix=C[k].tolist(),
                max_R_gap=float(abs(C-ref).max()),objective_gap=float(abs(v-r[0])),
                kkt_complementarity=float(comp),dual_min=float(np.linalg.eigvalsh(G).min()),
                max_target_gap=float(abs(C-target).max()),nll=float(v),seconds=elapsed,
                bfgs_iterations=n,polish_checks=it)

def reject():
    # Alternating cycle contrast in null(E) has zero variance.
    rows=np.array([[0,0],[0,1],[1,0],[1,1]])
    labels=np.column_stack([rows,np.arange(4)])
    C=np.array([np.eye(2),np.eye(2),np.diag([1.,0.])])
    V=sum(np.kron(h,c) for h,c in zip(kernels(labels.T),C))
    v=np.kron([1,-1,-1,1],[0,1])
    assert np.all(V@v==0)
    try:observed(labels,np.zeros((4,2)))(C)
    except ValueError as err:assert str(err)=="singular error contrasts"
    else:raise AssertionError("singular observed law")
    try:observed(labels[:,[0,0,2]],np.zeros((4,2)))
    except ValueError:return
    raise AssertionError("aliased components admitted")

start=time.process_time()
reject()
out={case:run(case) for case in ('forest','star')}
out['driver_cpu']=time.process_time()-start
ru=resource.getrusage(resource.RUSAGE_CHILDREN)
out['R_cpu']=ru.ru_utime+ru.ru_stime
print('REML_RESULT',json.dumps(out))
Path('/tmp/check.json').write_text(json.dumps(out,indent=2))
