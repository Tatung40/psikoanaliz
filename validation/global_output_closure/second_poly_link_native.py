import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,mirt
from mirt.results.fit_result import FitResult
from validation.mega_scientific_closure.univariate_kernel import vector,information
from validation.global_output_closure.second_poly_curve import solve
case=sys.argv[1];root=Path("validation-output/master/second_poly_link")/case;root.mkdir(parents=True,exist_ok=True);start=time.process_time()
q,w=np.polynomial.hermite.hermgauss(61);q*=np.sqrt(2);w/=np.sqrt(np.pi);summary={}
for form in("X","Y"):
 d=root/form;d.mkdir(exist_ok=True);claim=d/"CLAIM.json"
 if claim.exists():raise RuntimeError("Never repeat a completed or attempted calibration.")
 cfg=dict(case=case,model=case,fixed=False,common=False,estimation="ML",N=500,J=8,n_categories=4,prior=None);claim.write_text(json.dumps(cfg));x=pd.read_csv(Path("validation-output/master/pcm_link")/form/"data.csv")
 x.to_csv(d/"data.csv",index=False);(d/"CONFIG.json").write_text(json.dumps(cfg));pd.DataFrame(dict(theta=q,weight=w)).to_csv(d/"integration.csv",index=False)
 t=time.process_time();fit=mirt.fit_mirt(x.to_numpy(float),model=case,n_categories=4,max_iter=1000,tol=1e-8,n_quadpts=61,priors=None,compute_standard_errors=False,se_method="oakes")
 (d/"ITEM_FIT.json").write_text(json.dumps(fit.to_dict(include_standard_errors=False)));summary[form]=dict(new_Native_calibrations=1,CPU=time.process_time()-t,converged=bool(fit.converged))
 if not fit.converged:continue
 model=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model;v=vector(cfg,model.parameters)
 assert len(v)==fit.n_parameters==32 and all(np.asarray(mask,bool).all()for mask in model.free_parameter_masks.values())
 shaped=v.reshape(8,4);assert np.all((shaped[:,0]>.1001)&(shaped[:,0]<4.9999))and np.max(abs(shaped[:,1:]))<5.9999
 if case=="GRM":assert np.all(np.diff(shaped[:,1:],axis=1)>1e-4)
 for name,target in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  value=getattr(fit,name,None)
  assert value is None or np.array_equal(value,target)
 inf=information(cfg,model,x.to_numpy(float),q,w,v);inf["fit_LL_gap"]=abs(inf["common_logLik"]-fit.log_likelihood);inf["preflight"]=bool(inf["preflight"]and inf["fit_LL_gap"]<=1e-6)
 (d/"Python_INFORMATION.json").write_text(json.dumps(inf));summary[form]["preflight"]=inf["preflight"]
(root/"NATIVE_DIAGNOSTICS.json").write_text(json.dumps(dict(forms=summary,CPU_seconds=time.process_time()-start,MC=0)))
print("SECOND_POLY_NATIVE="+json.dumps(dict(model=case,forms=summary,CPU=time.process_time()-start)),flush=True)
assert all(v.get("preflight")for v in summary.values()),"New full ML covariance prerequisite failed; preserve and stop this model."
t,weight=np.polynomial.hermite.hermgauss(30);t*=np.sqrt(2);weight/=np.sqrt(np.pi);p=[json.loads((root/f/"Python_INFORMATION.json").read_text())for f in("X","Y")];center=np.r_[p[0]["center"],p[1]["center"]];V=np.zeros((64,64));V[:32,:32]=p[0]["covariance"];V[32:,32:]=p[1]["covariance"]
results={m:solve(center,V,case,m,t,weight)for m in("HB","SL")}
(root/"PYTHON_CURVE_RAW.json").write_text(json.dumps(dict(model=case,center=center.tolist(),theta=t.tolist(),weight=weight.tolist(),methods=results,CPU_seconds=time.process_time()-start,calibrations=2,MC=0)))
assert all(v["passed"]for v in results.values())
