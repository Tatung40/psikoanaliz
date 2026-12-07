import json
from pathlib import Path
import numpy as np
root=Path("validation-output/master/eg");a=json.loads((root/"PILOT_INPUT.json").read_text());b=json.loads((root/"R_RAW.json").read_text());timing=json.loads((root/"PILOT_TIMING.json").read_text())
assert len(a)==len(b["cases"])==128
dp=ds=0.
for p,r in zip(a,b["cases"]):
 assert(p["cell"],p["rep"])==(r["cell"],r["rep"])
 dp=max(dp,float(np.max(abs(np.asarray(p["point"])-r["point"]))));ds=max(ds,float(np.max(abs(np.asarray(p["SEE"])-r["SEE"]))))
gates=dict(Rpoint=dp<=1e-8,RSEE=ds<=1e-8,cheap=timing["Python_CPU"]<10,finite=bool(all(np.isfinite(v["SEE"]).all()and np.all(np.asarray(v["SEE"])>0)for v in a)))
d=dict(passed=all(gates.values()),gates=gates,point_max=dp,SEE_max=ds,timing=timing,R_CPU=b["CPU_seconds"],coverage_claim=False,confirmation_executed=False)
(root/"COMPARISON.json").write_text(json.dumps(d,indent=2));print("MASTER_EG_PILOT="+json.dumps(d))
if not d["passed"]:raise SystemExit("Pilot prerequisite failed; no confirmation")
