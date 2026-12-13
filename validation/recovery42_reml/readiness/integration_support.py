"""Isolated adapter verification. Only aggregate metrics leave the runner."""
import ast, io, json, os, resource, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from core import multivariate_reml as api, reproducible as rr
from reports.excel_export import sanitize_excel_cell

HERE=Path(__file__).resolve().parent
ROLE=['Person','Item','Dimension','Score']
def inputs(mode):
    if mode=='sparse':
        f=pd.read_csv("validation/gtheory_advanced/examples/multivariate.csv")
        remove={(0,0,'A'),(1,3,'B')}
        f=f[[tuple(r) not in remove for r in f[ROLE[:3]].values]].copy()
        assert len(f)==62
        return f,None,None
    grid=[(0,0),(0,1),(1,0),(1,1)] if mode=='zero' else [(0,0),(1,0),(1,1),(2,1)]
    d=3
    rows=np.array([(p,i,k) for p,i in grid for k in range(d) if (p,i,k)!=(*grid[-1],0)])
    p,i,k=rows.T
    q=len(rows)
    reps=q+2
    X=np.eye(d)[k]
    H=np.array([p[:,None]==p,i[:,None]==i,(2*p+i)[:,None]==2*p+i]).astype(float)
    C=np.array([(1+.2*l)*np.eye(d)+.1*np.ones((d,d)) for l in range(3)])
    G=np.zeros_like(C)
    l=1 if mode=='zero' else 2
    C[l]=[[0,0,0],[0,1,.2],[0,.2,1.2]]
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
    f=pd.DataFrame([(int(a+3*t),int(b+2*t),'ABC'[c],v)
                    for t,block in enumerate(y) for (a,b,c),v in zip(rows,block)],columns=ROLE)
    return f,C,G

def negative(f):
    for bad in (pd.concat([f,f.iloc[:1]]),f.assign(Score=np.inf),
                f.assign(Item=f.Person),f.assign(Dimension='A')):
        try:api.multivariate(bad,*ROLE)
        except ValueError:pass
        else:raise AssertionError('invalid input admitted')
    _,labels,obs=api._design(f,*ROLE)
    d=len(labels)
    try:api._observed(*obs)(np.array([np.eye(d),np.eye(d),np.zeros((d,d))]))
    except ValueError as e:assert 'singular contrast law' in str(e)
    else:raise AssertionError('zero residual admits a cycle')

def export(raw):
    # Execute the repository's real table helpers without importing Streamlit.
    tree=ast.parse(Path("ui/dimensionality_localfit_view.py").read_text())
    defs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('_safe','_xlsx','_zip')]
    ns=dict(globals())
    exec(compile(ast.Module(body=defs,type_ignores=[]),'export_helpers','exec'),ns)
    labels=raw['dimensions']
    tables={name+'_raw':pd.DataFrame(M,index=labels,columns=labels) for name,M in raw['matrices'].items()}
    files={k+'.csv':ns['_safe'](df).to_csv(index=True).encode('utf-8-sig') for k,df in tables.items()}
    files['tables.xlsx']=ns['_xlsx'](tables)
    files['settings.json']=json.dumps(dict(raw['settings'],status=raw['status'],diagnostics=raw['diagnostics'])).encode()
    with zipfile.ZipFile(io.BytesIO(ns['_zip'](files))) as archive:
        meta=json.loads(archive.read('settings.json'))
        assert meta['status']=='EXPERIMENTAL' and meta['scope']==raw['settings']['scope']
        assert meta['input_sha256']==raw['settings']['input_sha256']
        for k,df in tables.items():
            for r in (pd.read_csv(io.BytesIO(archive.read(k+'.csv')),index_col=0),
                      pd.read_excel(io.BytesIO(archive.read('tables.xlsx')),sheet_name=k,index_col=0)):
                pd.testing.assert_frame_equal(df,r,check_dtype=False,rtol=1e-10,atol=1e-10)

def replay(rec,raw):
    manifest=rec.manifest()
    assert len(manifest['calls'])==1 and not manifest['unsupported']
    code=rr.python_code(manifest)
    with zipfile.ZipFile(io.BytesIO(rr.bundle(manifest,code))) as archive:
        archive.extractall('offline')
    script="""import runpy,json
r=runpy.run_path('analysis.py')['results'][0]
open('out.json','w').write(json.dumps(r,default=lambda a:a.tolist()))"""
    def execute():
        return subprocess.run([sys.executable,'-I','-c',script],cwd='offline',capture_output=True,text=True,timeout=60)
    r=execute()
    if r.returncode:raise AssertionError(r.stderr[-700:])
    result=json.loads(Path('offline/out.json').read_text())
    for key in ['dimensions','settings','status','counts']:
        assert raw[key]==result[key]
    for k,v in raw['matrices'].items():
        np.testing.assert_allclose(v,result['matrices'][k],rtol=1e-8,atol=1e-8)
    np.testing.assert_allclose(raw['diagnostics']['nll'],result['diagnostics']['nll'],rtol=1e-8,atol=1e-8)
    with Path('offline/runtime/core/multivariate_reml.py').open('a') as w:w.write('\n# tamper\n')
    r=execute()
    assert r.returncode and 'Calculation source hash mismatch' in r.stderr
def run(mode):
    f,C0,G0=inputs(mode)
    if mode=='sparse':negative(f)
    t=time.perf_counter()
    if mode=='zero':
        rr.begin("G-Theory")
        try:r=rr.public_call("core.multivariate_reml","multivariate",f,*ROLE)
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
        assert set(p[1 if mode=='zero' else 2])=={1,2}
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
    export(r)
    if mode=='zero':replay(rec,r)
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
