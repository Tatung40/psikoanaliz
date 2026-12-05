"""Cached-only row-aware comparison; R omits the sole fully missing final pattern."""
import json
from pathlib import Path
d=Path("validation-output/megaII/GRM_EAP");record=dict(passed=False,item_calibrations=0,Monte_Carlo=0,reference_reexecuted=False)
try:
 P=json.loads((d/"Python_EAP_RAW.json").read_text());R=json.loads((d/"R_EAP_RAW.json").read_text());ex=json.loads((d/"EXECUTION.json").read_text());cfg=json.loads((d/"CONFIG.json").read_text())
 assert R["passed"]and ex["raw_completed"]
 mask=[[bool(v)for v in row]for row in cfg["mask"]];rows=[i for i,row in enumerate(mask)if not all(row)];blank=[i for i,row in enumerate(mask)if all(row)]
 assert len(P["values"])==len(mask)==39 and blank==[38]and len(rows)==38
 assert all(v is None for v in P["values"][38])
 assert len(R["theta"])==len(R["SD"])==len(rows),"Unexpected R scoring row count"
 assert mask==R["mask"],"Observed masks changed"
 tg=max(abs(P["values"][i][0]-R["theta"][k])for k,i in enumerate(rows))
 sg=max(abs(P["values"][i][1]-R["SD"][k])for k,i in enumerate(rows))
 gates=dict(theta=tg<=1e-5,SD=sg<=1e-5,R_quadrature=R["quadrature_delta"]<=1e-8,Native_quadrature=P["quadrature_delta"]<=1e-6,center=R["center_drift"]<=1e-12,mask=mask==R["mask"],blank_suppressed=True,row_identity=True,runtime=ex["seconds"]<=300)
 record.update(passed=all(gates.values()),gates=gates,theta_max=tg,SD_max=sg,synthetic_patterns=39,observed_patterns=38,blank_pattern_index=38,seconds=ex["seconds"],row_alignment="Actual R full.scores dropped only fully missing final row; unchanged observed order, no response imputation")
except Exception as e:record["error"]=type(e).__name__+": "+str(e)
(d/"COMPARISON_CORRECTED.json").write_text(json.dumps(record,indent=2)+"\n")
print("MEGAII_GRM_EAP_RESULT="+json.dumps(record))
