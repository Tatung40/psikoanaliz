import json
from pathlib import Path
root=Path("validation-output/master/mfrm_fixed")
r=dict(R_information_exists=(root/"R_INFORMATION.json").exists(),R_totals_exists=(root/"R_TOTALS.json").exists())
for name in("R_FAILURE.json","R_TIMING.json","NATIVE_TIMING.json"):
 p=root/name
 if p.exists():r[name]=json.loads(p.read_text())
if r["R_information_exists"]:
 p=json.loads((root/"R_INFORMATION.json").read_text());r["R_information"]={k:p[k]for k in("passed","score","old_likelihood_gap","Jacobian_gap","condition","stability","Schur_gap","conditional_block_difference","center_drift")if k in p}
(root/"OFFLINE_FAILURE_AUDIT.json").write_text(json.dumps(r,indent=2));print("MASTER_MFRM_OFFLINE_FAILURE="+json.dumps(r))
