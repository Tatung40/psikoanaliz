import json,traceback
from pathlib import Path
import numpy as np
root=Path("validation-output/mega/univariate");records={}
for case in("PCM","NRM"):
 r=dict(passed=False)
 try:
  d=root/("partial_"+case+"_ML")/"EAP";P=json.loads((d/"Python_EAP_RAW.json").read_text());R=json.loads((d/"R_EAP_RAW.json").read_text());assert R["passed"],R.get("error");p=np.asarray(P["values"]);z=np.column_stack((R["theta"],R["SD"]));g=np.max(abs(p-z),axis=0)
  gates=dict(theta=bool(g[0]<=1e-5),SD=bool(g[1]<=1e-5),R_quad=R["quadrature_delta"]<=1e-8,Python_quad=P["quadrature_delta"]<=1e-6,center=R["center_drift"]<=1e-12)
  r.update(passed=all(gates.values()),gates=gates,theta_max=float(g[0]),SD_max=float(g[1]))
 except Exception:r["error"]=traceback.format_exc()
 records[case]=r
(root/"EAP_COMPARISON.json").write_text(json.dumps(dict(models=records,new_item_calibrations=0,Monte_Carlo=0),indent=2)+"\n");print("MEGA_PARTIAL_POLY_EAP="+json.dumps(records))
