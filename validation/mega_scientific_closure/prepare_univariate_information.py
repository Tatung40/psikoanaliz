"""Read saved native fits only; no successful calibration repeated."""
import json,traceback,copy,sys
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.mega_scientific_closure.univariate_kernel import vector,blocks,information
root=Path("validation-output/mega/univariate");records={}
for d in sorted(p for p in root.iterdir()if p.is_dir()and(not sys.argv[1:]or p.name in sys.argv[1:])):
 rec=dict(passed=False,new_calibrations=0)
 try:
  cfg=json.loads((d/"CONFIG.json").read_text());old=json.loads((d/"NATIVE_EXECUTION.json").read_text());assert old["calibration_completed"]and old["converged"],"Native calibration did not converge"
  fit=FitResult.from_dict(json.loads((d/"NATIVE_FIT.json").read_text()));m=fit.model;v=vector(cfg,m.parameters);b=blocks(cfg,v);case=cfg["case"]
  assert m.n_factors==1 and fit.n_parameters==len(v)
  if case=="NRM":assert np.all(b["a"][:,0]==0)and np.all(b["b"][:,0]==0)and np.max(abs(b["a"]))<4.9999 and np.max(abs(b["b"]))<5.9999
  else:
   assert np.max(abs(b["b"]))<5.9999
   if not cfg["fixed"]and case!="PCM":assert np.all((b["a"]>.1001)&(b["a"]<4.9999))
   if case=="3PL":assert np.all((b["c"]>.0001)&(b["c"]<.4999)),"Actual guessing parameter at bound"
  x=pd.read_csv(d/"data.csv").to_numpy();grid=pd.read_csv(d/"integration.csv");P=information(cfg,m,x,grid.theta.to_numpy(),grid.weight.to_numpy(),v)
  P["native_likelihood_identity"]=abs(P["common_logLik"]-fit.log_likelihood)
  posterior=getattr(fit,"log_posterior",None)
  P["native_posterior_identity"]=None if posterior is None else abs(P["common_objective"]-float(posterior))
  P["preflight"]=bool(P["preflight"]and P["native_likelihood_identity"]<=1e-6 and(P["native_posterior_identity"]is None or P["native_posterior_identity"]<=1e-6))
  (d/"Python_INFORMATION.json").write_text(json.dumps(P,indent=2)+"\n");rec.update(passed=P["preflight"],score_per_person=P["score_per_person"],native_likelihood_identity=P["native_likelihood_identity"])
 except Exception:rec["error"]=traceback.format_exc()
 records[d.name]=rec
(root/"NATIVE_INFORMATION_PREFLIGHT.json").write_text(json.dumps(records,indent=2)+"\n")
print("MEGA_UNIV_INFORMATION="+json.dumps(records))
