import json
from pathlib import Path
import numpy as np
root=Path("validation-output/master/second_mfrm_scoring");results={}
for case in("three_complete","three_missing","four_complete","four_missing"):
 d=root/case;p=json.loads((d/"NATIVE_SCORING_RAW.json").read_text())["records"];r=json.loads((d/"R_SCORING_RAW.json").read_text())["records"];gap={k:0. for k in("EAP","SD","WLE","SE","Native_sensitivity","R_sensitivity","Warm_score")};rows=0
 for mask,x in p.items():
  y=r[mask];assert x["totals"]==y["totals"];rows+=len(x["totals"])
  for field in("EAP","SD","WLE","SE"):gap[field]=max(gap[field],float(np.max(abs(np.array(x[field])-y[field]))))
  for field in("Native_sensitivity","Warm_score"):gap[field]=max(gap[field],x[field])
  gap["R_sensitivity"]=max(gap["R_sensitivity"],y["R_sensitivity"])
 gates={k:v<=(1e-4 if k in("WLE","SE")else 1e-8 if k=="Warm_score"else 1e-6)for k,v in gap.items()}
 results[case]=dict(passed=all(gates.values()),gates=gates,max_differences=gap,mathematical_total_count=rows,masks=len(p))
res=dict(passed=all(x["passed"]for x in results.values()),profiles=results,Native_CPU=json.loads((root/"NATIVE_CPU.json").read_text())["CPU_seconds"],R_CPU=json.loads((root/"R_CPU.json").read_text())["CPU_seconds"],new_calibrations=0,MC=0,no_person_rows=True,no_CI_coverage_claim=True)
(root/"COMPARISON.json").write_text(json.dumps(res,indent=2));print("SECOND_MFRM_SCORING_COMPARISON="+json.dumps(res),flush=True);assert res["passed"]
