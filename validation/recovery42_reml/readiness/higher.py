"""Isolated adapter verification. Only aggregate metrics leave the runner."""
import ast, io, json, os, resource, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from core import reml_candidate as api, reproducible as rr
from reports.excel_export import sanitize_excel_cell

HERE=Path(__file__).resolve().parent
ROLE=['Person','Item','Dimension','Score']
def inputs(mode):
    d=5 if mode=='zero' else 4
    rows=np.array([(p,i,k) for p,i in [(0,0),(0,1),(1,0)] for k in range(d)])
    p,i,k=rows.T
    q=len(rows)
    reps=q+2
    X=np.eye(d)[k]
    H=np.array([p[:,None]==p,i[:,None]==i,(2*p+i)[:,None]==2*p+i]).astype(float)
    C=np.array([(1+.2*l)*np.eye(d)+.1*np.ones((d,d)) for l in range(3)])
    G=np.zeros_like(C)
    l=1 if mode=='zero' else 2
    C[l,0,:]=0; C[l,:,0]=0
    G[l,0,0]=.05
    if mode=='zero':
        C[0]=0
        G[0]=.05*np.eye(d)
    def cov(A):
        return (H*A[:,k[:,None],k]).sum(0)
    V=cov(C)
    np.linalg.cholesky(V)
    mats=[]; wanted=[]
    for l in range(3):
        for a in range(d):
            for b in range(a+1):
                delta=np.zeros_like(C)
                delta[l,a,b]=delta[l,b,a]=1
                mats.append(cov(delta).ravel())
                wanted.append(2*(G*delta).sum())
    M=np.array(mats)
    assert np.linalg.matrix_rank(M)==len(M)
    D=(M.T@np.linalg.solve(M@M.T,wanted)).reshape(q,q)
    S=reps*V-X@np.linalg.solve(X.T@np.linalg.solve(V,X),X.T)-V@D@V
    y=helmert(reps)[:q].T@np.linalg.cholesky(S).T
    np.testing.assert_allclose(y.T@y,S,rtol=1e-10,atol=1e-10)
    f=pd.DataFrame([(int(a+3*t),int(b+2*t),'ABCDE'[c],v)
                    for t,block in enumerate(y) for (a,b,c),v in zip(rows,block)],columns=ROLE)
    s=np.linspace(.8,1.2,d)
    f.Score*=s[np.tile(k,reps)]
    return f,C*np.outer(s,s),G/np.outer(s,s)

def run(mode):
    f,C0,G0=inputs(mode)
    if mode=='sparse':negative(f)
    t=time.perf_counter()
    if mode=='replay':
        rr.begin("G-Theory")
        try:r=rr.public_call("core.reml_candidate","multivariate",f,*ROLE)
        finally:rec=rr.finish()
    else:r=api.multivariate(f,*ROLE)
    seconds=time.perf_counter()-t
    assert r['dimensions']==list(f.Dimension.unique()) and r['status']=='EXPERIMENTAL'
    assert list(r['matrices'])==['universe','facet','residual']
    C=np.array(list(r['matrices'].values()))
    Y,labels,obs=api._design(f,*ROLE)
    evaluate=api._observed(*obs)
    value,G=evaluate(C)
    np.testing.assert_allclose(C,C.transpose(0,2,1),rtol=1e-12,atol=0)
    if C0 is not None:
        np.testing.assert_allclose(C,C0,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(G,G0,rtol=1e-10,atol=1e-10)
        p=r['diagnostics']['pivots']
        assert set(p[1 if mode=='zero' else 2])==set(range(1,len(labels)))
        if mode=='zero':assert p[0]==[]
    else:assert r['diagnostics']['path']=='sparse'
    with tempfile.TemporaryDirectory() as tmp:
        a,H,X,y=obs
        np.savetxt(Path(tmp)/'scores.csv',np.column_stack([pd.factorize(f.Person)[0],pd.factorize(f.Item)[0],a,y]),delimiter=',',fmt='%.17g')
        subprocess.run(['Rscript','--vanilla',str(HERE/'reference.R'),mode],cwd=tmp,check=True)
        ref=np.loadtxt(Path(tmp)/'reference.txt')
    R,D=ref[1:].reshape((2,)+C.shape)
    rnll,grad=evaluate(R)
    np.testing.assert_allclose(rnll,ref[0],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(grad,D,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(C,R,rtol=1e-8,atol=1e-8)
    metrics=dict(mode=mode,seconds=seconds,diagnostics=r['diagnostics'],covariance_gap=float(abs(R-C).max()),
                 likelihood_gap=float(abs(rnll-ref[0])),gradient_gap=float(abs(grad-D).max()),
                 matrices=C.tolist())
    print('NUMERICAL',json.dumps(metrics),flush=True)

    return metrics

if __name__=='__main__':
    t=time.process_time()
    import traceback
    results={}
    for mode in sys.argv[1:]:
        try:results[mode]=run(mode)
        except Exception as e:
            traceback.print_exc()
            results[mode]=dict(failed=type(e).__name__)
    ru=resource.getrusage(resource.RUSAGE_CHILDREN)
    out=dict(results=results,driver_cpu=time.process_time()-t,child_cpu=ru.ru_utime+ru.ru_stime)
    Path('/tmp/check.json').write_text(json.dumps(out,indent=2))
    print('REML_RESULT',json.dumps(out))
    assert results and not any('failed' in x for x in results.values())
