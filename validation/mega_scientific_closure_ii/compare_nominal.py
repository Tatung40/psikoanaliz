"""Offline comparison only, after durable raw artifact upload."""
import json,os,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);names=sys.argv[2:]
for name in names:
 d=root/name;rec=dict(model=name,passed=False,new_item_calibrations=0,Monte_Carlo=0)
 try:
  P=json.loads((d/"Python.json").read_text());R=json.loads((d/"R_INFORMATION.json").read_text());ex=json.loads((d/"EXECUTION.json").read_text());rec["execution"]=ex
  if not(P.get("preflight")and R.get("passed_preflight")):raise ValueError("Failed preflight: "+str(P.get("error",""))+" / "+str(R.get("error","R incomplete")))
  C=np.asarray(R["covariance"]);D=np.asarray(P["covariance"]);s=np.sqrt(np.diag(C));t=np.sqrt(np.diag(D));prob=float(np.max(abs(np.asarray(P["probability"])-np.asarray(R["probability"]).transpose(1,0,2))))
  gap=float(np.max(abs(C-D)/(s[:,None]*s[None,:])));sd=float(np.max(abs(s-t)))
  gates=dict(center=R["center_drift"]<=1e-12 and R["free_coordinate_center_gap"]<=1e-12,probability=prob<=1e-10 and max(R["full_probability_identity"],P["full_probability_identity"])<=1e-10,Jacobian=R["Jacobian_gap"]<=1e-8,score=max(R["score_per_person"],P["score_per_person"])<=1e-5,condition=max(R["condition"],P["condition"])<=1e8,SE=bool(np.all(abs(s-t)<=1e-5+.001*abs(s))),covariance=gap<=.001,stability=max(R["information_stability"],P["information_stability"])<=.001,likelihood=max(R["likelihood_identity"],P["likelihood_identity"])<=1e-6,acceleration=max(R["acceleration_identity"],P["acceleration_identity"])<=1e-8,coordinates=R["full_coordinates"]==P["full_coordinates"],runtime=ex["total_seconds"]<=900)
  rec.update(passed=all(gates.values()),gates=gates,SE_max=sd,standardized_covariance_max=gap,probability_max=prob,Python=P,R=R)
 except Exception as e:rec["error"]=type(e).__name__+": "+str(e)
 (d/"COMPARISON.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
 print("MEGAII_A_RESULT="+json.dumps({k:v for k,v in rec.items()if k not in("Python","R")}))
 if os.getenv("GITHUB_OUTPUT"):
  with open(os.environ["GITHUB_OUTPUT"],"a")as f:f.write("passed="+str(rec["passed"]).lower()+"\n")
