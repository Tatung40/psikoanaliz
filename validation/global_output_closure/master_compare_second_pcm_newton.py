import json
from pathlib import Path
import numpy as np
from validation.global_output_closure.master_pcm_curve import probabilities
root=Path("validation-output/master/second_pcm_newton");p=json.loads((root/"PYTHON_RAW.json").read_text());r=json.loads((root/"R_NEWTON_RAW.json").read_text());out={}
for method in ("HB","SL"):
 a=p["methods"][method];b=r["methods"][method];V=np.array(b["covariance"]);s=np.sqrt(np.diag(V));delta=abs(np.array(a["covariance"])-V)/np.outer(s,s)
 prob=probabilities(p["center"][:24],(np.array(p["theta"])-b["AB"][1])/b["AB"][0]).transpose(1,0,2).reshape(30,32)
 gaps=dict(AB=float(np.max(abs(np.array(a["AB"])-b["AB"]))),SE=float(np.max(abs(np.array(a["SE"])-b["SE"]))),stdcov=float(delta.max()),Jacobian=float(np.max(abs(np.array(a["Jacobian"])-b["Jacobian"]))),probability=float(np.max(abs(prob-np.array(b["probability"])))))
 gates=dict(prerequisites=bool(a["passed"]and b["passed"]),AB=gaps["AB"]<=1e-5,SE=bool(np.all(abs(np.array(a["SE"])-b["SE"])<=1e-5+.001*s)),stdcov=gaps["stdcov"]<=.001,Jacobian=gaps["Jacobian"]<=1e-8,probability=gaps["probability"]<=1e-10)
 out[method]=dict(passed=all(gates.values()),gates=gates,max_differences=gaps)
result=dict(passed=all(x["passed"]for x in out.values()),methods=out,Native_CPU=0,reused_Native_original_CPU=p["CPU_seconds"],R_CPU=r["CPU_seconds"],new_itemfits=0,MC=0,no_CI_claim=True)
(root/"COMPARISON.json").write_text(json.dumps(result,indent=2));print("SECOND_PCM_NEWTON_COMPARISON="+json.dumps(result));assert result["passed"]
