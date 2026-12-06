
import json,numpy as np
from pathlib import Path
root=Path("validation-output/megaIII/scalar")
out={}
for d in sorted(root.glob("partial_*_ML")):
 try:
  a=json.loads((d/"Python_INFORMATION.json").read_text());b=json.loads((d/"R_INFORMATION.json").read_text());assert a["preflight"]and b["passed"]
  v=np.asarray(a["covariance"]);r=np.asarray(b["covariance"]);sd=np.asarray(a["SE"]);rs=np.asarray(b["SE"])
  pp=np.asarray(a["probability"]);rp=np.asarray(b["probability"]).transpose(1,0,2);prob=float(np.max(abs(pp-rp)))
  dif=float(np.max(abs(sd-rs)));cov=float(np.max(abs((v-r)/(rs[:,None]*rs[None,:]))))
  gates=dict(Native=bool(a["preflight"]),R=bool(b["passed"]),probability=prob<=1e-10,SE=bool(np.all(abs(sd-rs)<=1e-5+.001*abs(rs))),covariance=cov<=.001,center=float(np.max(abs(np.asarray(a["center"])-np.asarray(b["center"]))))<=1e-12)
  out[d.name]=dict(passed=all(gates.values()),gates=gates,SD_max=dif,standardized_covariance_max=cov,probability_max=prob,R_calibration_parameter_gap=b["calibration_parameter_gap"],R_calibration_objective_gap=b["calibration_objective_gap"],R_seconds=b["seconds"],Native_score=a["score_per_person"],R_score=b["score"],R_condition=b["condition"],R_stability=b["stability"])
 except Exception as e:
  raw=json.loads((d/"R_INFORMATION.json").read_text())if(d/"R_INFORMATION.json").exists()else None
  local=json.loads((d/"NATIVE_JOINT_DECISION.json").read_text())if(d/"NATIVE_JOINT_DECISION.json").exists()else None
  out[d.name]=dict(passed=False,error=repr(e),R_raw_decision=raw,Native_raw_decision=local)
(root/"PORT_AGGREGATE.json").write_text(json.dumps(out,indent=2,allow_nan=False));print("MEGAIII_PORT_AGGREGATE="+json.dumps(out,allow_nan=False))
