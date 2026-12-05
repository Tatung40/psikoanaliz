"""All old numerical gates; no threshold edits, CI or coverage promotion."""
import json,traceback
from pathlib import Path
import numpy as np,pandas as pd
root=Path("validation-output/mega/univariate");records={}
for d in sorted(p for p in root.iterdir()if p.is_dir()and p.name in("partial_GRM_ML","partial_3PL_ML")):
 rec=dict(passed=False)
 try:
  cfg=json.loads((d/"CONFIG.json").read_text());P=json.loads((d/"Python_INFORMATION.json").read_text());R=json.loads((d/"R_INFORMATION.json").read_text());assert P["preflight"]and R["passed"],R.get("error")
  C=np.asarray(R["covariance"]);D=np.asarray(P["covariance"]);s=np.sqrt(np.diag(C));t=np.sqrt(np.diag(D));pr=np.asarray(R["probability"]).transpose(1,0,2);pg=float(np.max(abs(pr-P["probability"])));sg=float(np.max(abs(s-t)));cg=float(np.max(abs(C-D)/(s[:,None]*s[None,:])))
  masks=np.asarray(cfg["mask"],bool);rdiag=json.loads((d/"R_CALIBRATION_DIAGNOSTICS.json").read_text())
  gates=dict(center=max(R["center_gap"],R["center_drift"])<=1e-12,probability=pg<=1e-10,Jacobian=R["Jacobian_gap"]<=1e-8,score=max(R["score"],P["score_per_person"],rdiag["score_at_R"])<=1e-5,condition=max(R["condition"],P["condition"])<=1e8,SE=bool(np.all(abs(s-t)<=1e-5+.001*abs(s))),covariance=cg<=.001,stability=max(R["stability"],P["information_stability"])<=.001,calibration_parameters=R["calibration_parameter_gap"]<=.001,calibration_objective=R["calibration_objective_gap"]<=.001,convergence=rdiag["convergence"]==0,likelihood=P["native_likelihood_identity"]<=1e-6,mask=np.array_equal(masks,np.asarray(rdiag["mask"],bool)))
  rec.update(passed=all(gates.values()),gates=gates,SE_max=sg,standardized_covariance_max=cg,probability_max=pg,config=cfg,Python=P,R=R)
 except Exception:rec["error"]=traceback.format_exc()
 records[d.name]=rec;(d/"COMPARISON.json").write_text(json.dumps(rec,indent=2)+"\n")
(root/"COMPARISON.json").write_text(json.dumps(dict(models=records),indent=2)+"\n")
print("MEGAII_B_RESULT="+json.dumps({k:{a:b for a,b in v.items()if a not in("Python","R","config")}for k,v in records.items()}))
