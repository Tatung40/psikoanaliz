import json
from pathlib import Path
import numpy as np
d=Path("validation-output/megaII/GRM_EAP");record=dict(passed=False,item_calibrations=0,Monte_Carlo=0)
try:
 P=json.loads((d/"Python_EAP_RAW.json").read_text());R=json.loads((d/"R_EAP_RAW.json").read_text());ex=json.loads((d/"EXECUTION.json").read_text());cfg=json.loads((d/"CONFIG.json").read_text());assert R["passed"]and ex["raw_completed"]
 p=np.asarray(P["values"],float);r=np.column_stack((R["theta"],R["SD"])).astype(float);mask=np.asarray(cfg["mask"],bool);rows=~mask.all(1);assert p.shape==r.shape==(39,2)
 tg=float(np.max(abs(p[rows,0]-r[rows,0])));sg=float(np.max(abs(p[rows,1]-r[rows,1])))
 gates=dict(theta=tg<=1e-5,SD=sg<=1e-5,R_quadrature=R["quadrature_delta"]<=1e-8,Native_quadrature=P["quadrature_delta"]<=1e-6,center=R["center_drift"]<=1e-12,mask=np.array_equal(mask,np.asarray(R["mask"],bool)),blank_suppressed=bool(np.isnan(p[-1]).all()),runtime=ex["seconds"]<=300)
 record.update(passed=all(gates.values()),gates=gates,theta_max=tg,SD_max=sg,synthetic_patterns=39,seconds=ex["seconds"])
except Exception as e:record["error"]=type(e).__name__+": "+str(e)
(d/"COMPARISON.json").write_text(json.dumps(record,indent=2)+"\n");print("MEGAII_GRM_EAP_RESULT="+json.dumps(record))
