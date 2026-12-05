"""No reference fits here. Actual completed profiles only, after raw persistence."""
import json,traceback
from pathlib import Path
import numpy as np,pandas as pd
root=Path("validation-output/mega/expansion");records={}
for f in sorted(root.glob("*/*/EXECUTION.json")):
 d=f.parent;e=json.loads(f.read_text());rec=dict(passed=False,execution=e)
 try:
  assert e.get("reference_completed")and all(e["calibration_gates"].values()),e.get("error","Calibration failed")
  P=json.loads((d/"Python.json").read_text());R=json.loads((d/"R_INFORMATION.json").read_text());assert P["preflight"]and R["passed_preflight"],R.get("error")
  Q=int(json.loads((d/"settings.json").read_text())["q"]);grid=pd.read_csv(d/"integration.csv");nodes=grid.iloc[:,:Q].to_numpy();pr=np.asarray(R["probability"]).transpose(1,0,2)
  if Q==2:pr=pr[np.flatnonzero(abs(nodes[:,0]-nodes[:,1])<1e-12)]
  C=np.asarray(R["covariance"]);D=np.asarray(P["covariance"]);s=np.sqrt(np.diag(C));t=np.sqrt(np.diag(D));pg=float(np.max(abs(pr-P["probability"])));sg=float(np.max(abs(s-t)));cg=float(np.max(abs(C-D)/(s[:,None]*s[None,:])))
  gates=dict(center=R["center_drift"]<=1e-12 and R["free_coordinate_center_gap"]<=1e-12,probability=pg<=1e-10,Jacobian=R["Jacobian_gap"]<=1e-8,score=max(R["score_per_person"],P["score_per_person"])<=1e-5,condition=max(R["condition"],P["condition"])<=1e8,SE=bool(np.all(abs(s-t)<=1e-5+.001*abs(s))),covariance=cg<=.001,stability=max(R["information_stability"],P["information_stability"])<=.001,likelihood=max(R["likelihood_identity"],P["likelihood_identity"])<=1e-6,acceleration=P["acceleration_identity"]<=1e-8,mask=np.array_equal(np.asarray(json.loads((d/"R_MASK.json").read_text())["mask"],bool),np.asarray(P["mask"],bool)))
  rec.update(passed=all(gates.values()),gates=gates,SE_max=sg,standardized_covariance_max=cg,probability_max=pg,Python=P,R=R)
 except Exception:rec["error"]=traceback.format_exc()
 records[e["profile"]]=rec;(d/"COMPARISON.json").write_text(json.dumps(rec,indent=2)+"\n")
(root/"COMPARISON.json").write_text(json.dumps(dict(models=records),indent=2)+"\n")
print("MEGA_EXPANSION="+json.dumps({k:{a:b for a,b in v.items()if a not in("Python","R")}for k,v in records.items()}))
