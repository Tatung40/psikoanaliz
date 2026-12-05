import json,traceback
from pathlib import Path
import numpy as np
from validation.mega_scientific_closure.link_kernel import gradient
ROOT=Path("validation-output/mega/link");records={}
for d in ROOT.iterdir():
 if not d.is_dir():continue
 rec=dict(passed=False)
 try:
  P=json.loads((d/"Python.json").read_text());R=json.loads((d/"R_RAW.json").read_text());cfg=json.loads((d/"INPUT.json").read_text());assert R["passed"],R.get("error")
  methods={};fixed=cfg["case"]=="1PL_fixed"
  for key,p in P.items():
   r=R["methods"][key];V=np.asarray(r["covariance"]);C=np.asarray(p["covariance"]);s=np.sqrt(np.diag(V));active=np.flatnonzero(s>0);std=float(np.max(abs(C-V)[np.ix_(active,active)]/(s[active,None]*s[None,active])));se=float(np.max(abs(np.sqrt(np.diag(C))-s)))
   score=0. if fixed else float(np.max(abs(gradient([r["B"],r["A"]],*cfg["centers"],cfg["J"],key,False,cfg["case"]=="3PL"))))
   point=max(abs(p["A"]-r["A"]),abs(p["B"]-r["B"]));gates=dict(point=point<=1e-5,SE=bool(np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*abs(s))),covariance=std<=.001,R_objective_stationarity=score<=1e-5,native_stability=p["stability"]<=.001,matched_sampling_covariance=cfg["full_joint_ML"]and cfg["independent_forms"])
   methods[key]=dict(passed=all(gates.values()),gates=gates,point_max=point,SE_max=se,standardized_covariance_max=std,R_score=score)
  rec.update(methods=methods,passed=all(v["passed"]for v in methods.values()))
 except Exception:rec["error"]=traceback.format_exc()
 records[d.name]=rec
(ROOT/"COMPARISON.json").write_text(json.dumps(dict(models=records,new_calibrations=0,Monte_Carlo=0),indent=2)+"\n");print("MEGA_LINK_COMPARE="+json.dumps(records))
