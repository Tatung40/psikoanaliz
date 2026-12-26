from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import mirt
from mirt.estimation.priors import default_priors
from .kernel import Objective


def save(path, record):
    def simple(x):
        return x.tolist() if isinstance(x, np.ndarray) else x.item()
    path.write_text(json.dumps(record,default=simple,allow_nan=False,indent=1)+"\n")


def data(idx, form, folder):
    seed = np.random.SeedSequence([20261225,319,35001,idx,0,0,form])
    rng = np.random.default_rng(seed)
    if idx==0:
        n,j=45000,12
        a=np.linspace(1.8,2.4,j).reshape(-1,2).T.ravel()
        b=np.linspace(-.3,.3,j)
        z=rng.standard_normal(n)
        from scipy.special import expit
        x=(rng.random((n,j))<.15+.72*expit((z[:,None]-b)*a)).astype(float)
        x[np.random.default_rng(2026120502).random(x.shape)<.05]=np.nan
        return x
    from .patterns import generate
    return generate(idx, form, rng, folder)


def run(name, folder, rec):
    assert mirt.__version__=="1.2.0"
    profile, model, mode, precision=name.split('_')
    k=int(model[0])
    if profile=='A':
        x=np.loadtxt(f'tests/fixtures/irt_b11/data_irt{k}pl_ok.csv',delimiter=',',skiprows=1)
    else:
        idx=int(profile[1:])
        x=data(idx,int(precision=='Y'),folder)
    n,j=x.shape
    ctx=Objective(x,k,mode=='MAP')
    tol,limit=((1e-4,5000) if precision=='loose' else
               (1e-8,1000) if k==3 and profile!='A' else (1e-10,50000))
    rec.update(model=model,estimation=mode,N=n,J=j,tol=tol,max_iter=limit,
               data_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    save(folder/'input.json',rec)
    np.savetxt(folder/'data.csv',x,delimiter=',',fmt='%.0f')
    np.savetxt(folder/'gh.csv',np.column_stack((ctx.nodes,ctx.w)),delimiter=',')
    t=time.process_time()
    fit=mirt.fit_mirt(x,model=model,priors=default_priors(model) if mode=='MAP' else None,
                      max_iter=limit,tol=tol,n_quadpts=61,compute_standard_errors=False)
    rec.update(cpu_fit=time.process_time()-t,em_converged=fit.converged,
               iterations=fit.n_iterations,em_ll=fit.log_likelihood,
               em_posterior=fit.log_posterior,em_aic=fit.aic,em_bic=fit.bic)
    def vec(fit):
        return np.concatenate([fit.model.parameters[key].ravel() for key in
                ('discrimination','difficulty','guessing','upper')[:k]])
    v=vec(fit)
    rec['em_center']=v.copy()
    save(folder/'em.json',rec)
    ll,lp=ctx.value(v)[:2]
    gap=max(abs(ll-fit.log_likelihood),abs(ll+lp-fit.log_posterior) if mode=='MAP' else 0)
    rec['em_identity']=gap
    if not gap<=1e-6 or fit.n_parameters!=len(v):
        raise ArithmeticError("EM identity")
    if profile=='A' and k==4 and mode=='ML':
        from core.irt_4pl_ml_refine import refine_4pl_ml
        fit,rec['refine']=refine_4pl_ml(fit,x,61)
        if rec['refine']['accepted']:
            raise ArithmeticError("outside original d-box control")
    trace=rec['trace']=[]
    try:
        v=ctx.polish(v,trace)
    except ValueError:
        rec["terminal_iteration"]=len(trace)-1
        raise
    rec['center']=v
    np.savetxt(folder/'point.txt',v)
    ctx.diagnostics(v,rec)
    if not fit.converged:
        raise ValueError("EM nonconvergence")
    if profile=='A' and mode=='ML' and (k==4 or abs(rec['LL']+22596.29017964)>1e-6):
        raise ValueError("negative control or LL anchor")
    rec['passed']=True


if __name__=='__main__':
    folder=Path(sys.argv[1])
    rec={'passed':False}
    try:
        if folder.name=='decimal':
            from .audit import precision
            rec.update(gaps=precision(),passed=True)
        else:
            run(folder.name,folder,rec)
    except Exception as exc:
        rec.update(error=repr(exc))
        raise
    finally:
        save(folder/'native.json',rec)
