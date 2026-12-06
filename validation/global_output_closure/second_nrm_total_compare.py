import json
from pathlib import Path
import numpy as np
d=Path("validation-output/master/second_nrm_total");p=json.loads((d/"PYTHON_RAW.json").read_text());r=json.loads((d/"R_RAW.json").read_text());gaps=dict(theta=0.,SD=0.,Native_sensitivity=0.,R_sensitivity=0.,label=p["label_gap"],probability=r["probability_gap"],center=r["center_drift"]);scores=0
for m in map(str,range(1,256)):
 x=p["fine"][m];y=r["fine"][m];assert x["totals"]==y["totals"];scores+=len(x["totals"])
 for field in("theta","SD"):
  gaps[field]=max(gaps[field],float(np.max(abs(np.array(x[field])-y[field]))))
  gaps["Native_sensitivity"]=max(gaps["Native_sensitivity"],float(np.max(abs(np.array(x[field])-p["coarse"][m][field]))))
  gaps["R_sensitivity"]=max(gaps["R_sensitivity"],float(np.max(abs(np.array(y[field])-r["coarse"][m][field]))))
gates={k:v<=(1e-10 if k=="probability"else 1e-12 if k in("label","center")else 1e-6)for k,v in gaps.items()}
result=dict(passed=all(gates.values()),gates=gates,max_differences=gaps,masks=255,partial_masks=254,score_totals=scores,Native_CPU=p["CPU_seconds"],R_CPU=r["CPU_seconds"],new_itemfits=0,MC=0,scope="Known-item conditional posterior of explicitly weighted observed total; not pattern EAP or sampling inference")
(d/"COMPARISON.json").write_text(json.dumps(result,indent=2));print("SECOND_NRM_TOTAL_COMPARISON="+json.dumps(result));assert result["passed"]
