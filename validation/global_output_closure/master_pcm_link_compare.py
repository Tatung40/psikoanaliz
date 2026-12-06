"""Full independent R information gates, before any linking uncertainty."""
import json
from pathlib import Path
import numpy as np
root=Path("validation-output/master/pcm_link");records={}
for form in("X","Y"):
 d=root/form;p=json.loads((d/"Python_INFORMATION.json").read_text());r=json.loads((d/"R_INFORMATION.json").read_text())
 assert p["preflight"]and r["passed"],(form,p.get("preflight"),r)
 V=np.asarray(r["covariance"]);P=np.asarray(p["covariance"]);s=np.sqrt(np.diag(V));gap=float(np.max(abs(P-V)/(s[:,None]*s[None,:])));se=float(np.max(abs(np.sqrt(np.diag(P))-s)))
 pp=np.asarray(p["probability"]);rr=np.asarray(r["probability"]).transpose(1,0,2);prob=float(np.max(abs(pp-rr)))
 gates=dict(SE=bool(np.all(abs(np.sqrt(np.diag(P))-s)<=1e-5+.001*s)),covariance=gap<=.001,probability=prob<=1e-10,center=float(np.max(abs(np.asarray(p["center"])-r["center"])))<=1e-12,Jacobian=r["Jacobian_gap"]<=1e-8,score=r["score"]<=1e-5,PD=bool(np.linalg.eigvalsh(V)[0]>0),condition=r["condition"]<=1e8,Richardson=r["stability"]<=.001)
 records[form]=dict(passed=all(gates.values()),gates=gates,SE_max=se,standardized_covariance_max=gap,probability_max=prob)
(root/"FORM_COMPARISON.json").write_text(json.dumps(dict(passed=all(x["passed"]for x in records.values()),forms=records),indent=2))
print("MASTER_PCM_FORM_GATE="+json.dumps(records));assert all(x["passed"]for x in records.values())
