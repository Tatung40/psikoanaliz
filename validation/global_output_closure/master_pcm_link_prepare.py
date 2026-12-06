"""Minimum two independent ML form calibrations needed for a genuine covariance pair."""
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax
import mirt
from mirt.results.fit_result import FitResult
from validation.mega_scientific_closure.univariate_kernel import vector,information
ROOT=Path("validation-output/master/pcm_link");ROOT.mkdir(parents=True,exist_ok=True)
start=time.process_time();records=[];nodes,w=np.polynomial.hermite.hermgauss(61);nodes*=np.sqrt(2);w/=np.sqrt(np.pi)
for form,seed,mu in(("X",811,0.),("Y",812,.35)):
 d=ROOT/form;d.mkdir(exist_ok=True);claim=d/"CLAIM.json"
 if claim.exists():raise RuntimeError("Existing calibration claim: never repeat.")
 claim.write_text(json.dumps(dict(seed=[20261206,seed],N=500,J=8,C=4,mu=mu,latent_estimation="N01 in each form",ML=True)))
 rng=np.random.default_rng(np.random.SeedSequence([20261206,seed]));theta=rng.normal(mu,1,500);b=np.linspace(-1,1,8)[:,None]+[-.8,0,.8]
 p=softmax(theta[:,None,None]*np.arange(4)[None,None,:]-np.pad(np.cumsum(b,axis=1),((0,0),(1,0)))[None,:,:],axis=2)
 x=(rng.uniform(size=(500,8,1))>np.cumsum(p,axis=2)).sum(2).astype(float)
 pd.DataFrame(x,columns=["M%03d"%(j+1)for j in range(8)]).to_csv(d/"data.csv",index=False)
 cfg=dict(case="PCM",model="PCM",fixed=False,common=False,estimation="ML",N=500,J=8,n_categories=4,prior=None)
 (d/"CONFIG.json").write_text(json.dumps(cfg));pd.DataFrame(dict(theta=nodes,weight=w)).to_csv(d/"integration.csv",index=False)
 t=time.process_time();fit=mirt.fit_mirt(x,model="PCM",n_categories=4,max_iter=1000,tol=1e-8,n_quadpts=61,priors=None,compute_standard_errors=False,se_method="oakes")
 (d/"ITEM_FIT.json").write_text(json.dumps(fit.to_dict(include_standard_errors=False)))
 rec=dict(form=form,converged=bool(fit.converged),iterations=int(fit.n_iterations),fit_CPU=time.process_time()-t,new_Native_calibrations=1)
 if fit.converged:
  model=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model;v=vector(cfg,model.parameters)
  assert len(v)==24==fit.n_parameters and np.max(abs(v))<5.9999
  inf=information(cfg,model,x,nodes,w,v);inf["fit_logLik_gap"]=abs(inf["common_logLik"]-fit.log_likelihood)
  inf["preflight"]=bool(inf["preflight"]and inf["fit_logLik_gap"]<=1e-6)
  (d/"Python_INFORMATION.json").write_text(json.dumps(inf))
  rec["information_passed"]=inf["preflight"]
 records.append(rec)
(ROOT/"NATIVE_DIAGNOSTICS.json").write_text(json.dumps(dict(records=records,CPU_seconds=time.process_time()-start,MC_coverage=0),indent=2))
print("MASTER_PCM_NATIVE="+json.dumps(dict(records=records,CPU_seconds=time.process_time()-start)))
assert len(records)==2 and all(r.get("information_passed")for r in records),"Native matched covariance prerequisite failed; stop, no R."
