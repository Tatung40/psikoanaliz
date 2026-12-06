
"""One bounded joint observed-ML continuation. Original unsuccessful EM remains archived."""
import copy,json,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from mirt.results.fit_result import FitResult
from mirt.estimation.base import _parameter_bounds
from validation.mega_scientific_closure.univariate_kernel import vector,function,apply,information
d=Path("validation-output/megaIII/scalar/partial_GPCM_ML");cpu=time.process_time();start=time.monotonic()
dump=lambda n,x:(d/n).write_text(json.dumps(x,indent=2,default=lambda x:x.tolist()if hasattr(x,"tolist")else x.item(),allow_nan=False))
cfg=json.loads((d/"CONFIG.json").read_text());old=json.loads((d/"NATIVE_EXECUTION.json").read_text());assert not old["converged"]and old["n_iterations"]==1000
assert cfg["case"]=="GPCM"and cfg["estimation"]=="ML"and cfg["N"]==500 and cfg["J"]==8 and cfg["settings"]==dict(max_iter=1000,tol=1e-8,n_quadpts=61)
fit=FitResult.from_dict(json.loads((d/"NATIVE_FIT.json").read_text()));model=copy.deepcopy(fit.model)
assert tuple(_parameter_bounds(model,"discrimination"))==(.1,5.)and tuple(_parameter_bounds(model,"steps"))==(-6.,6.)
x=pd.read_csv(d/"data.csv").to_numpy(float);np.testing.assert_array_equal(np.isnan(x),np.asarray(cfg["mask"],bool))
grid=pd.read_csv(d/"integration.csv");nodes=grid.theta.to_numpy();w=grid.weight.to_numpy();assert len(nodes)==61
v=vector(cfg,model.parameters);fun=function(cfg,model,x,nodes,w);base=fun(v)
assert abs(base-fit.log_likelihood)<=1e-6
bounds=[pair for j in range(8)for pair in [(.1,5.)]+[(-6.,6.)]*3];last=[base]
def objective(z):
 if time.monotonic()-start>120:raise TimeoutError("Prospective120s continuation bound")
 return -fun(z)
def callback(z):
 ll=fun(z)
 if ll<last[0]-1e-10:raise ValueError("Joint marginal likelihood decreased")
 last[0]=ll
try:
 result=minimize(objective,v,jac="3-point",method="L-BFGS-B",bounds=bounds,callback=callback,options=dict(maxiter=200,ftol=1e-12,gtol=1e-8,maxls=30))
 candidate=result.x;ll=fun(candidate)
 raw=dict(success=bool(result.success),message=str(result.message),iterations=int(result.nit),original_EM_converged=False,original_EM_iterations=1000,original_logLik=base,candidate_logLik=ll,center=candidate.tolist(),nondecreasing=bool(ll>=base-1e-10),CPU_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start)
 dump("NATIVE_JOINT_RAW.json",raw)
 if not raw["success"]or not raw["nondecreasing"]:raise ValueError("Actual joint optimizer/likelihood gate failed")
 t=time.monotonic()
 rec=information(cfg,model,x,nodes,w,candidate)
 rec["local_refinement"]=raw
 dump("Python_INFORMATION.json",rec)
 if time.monotonic()-t>120:raise TimeoutError("Prospective120s information bound")
 if not rec["preflight"]:raise ValueError("Actual stationarity/PD/conditioning/stability gate failed")
 apply(cfg,model,candidate);refined=copy.copy(fit);refined.model=model;refined.log_likelihood=ll;refined.converged=True
 dump("NATIVE_REFINED_FIT.json",refined.to_dict(include_standard_errors=False))
 dump("NATIVE_JOINT_DECISION.json",dict(passed=True,CPU_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,new_joint_refinements=1,new_EM_fits=0))
except Exception as e:
 dump("NATIVE_JOINT_DECISION.json",dict(passed=False,error=repr(e),CPU_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,new_joint_refinements=1,new_EM_fits=0))
