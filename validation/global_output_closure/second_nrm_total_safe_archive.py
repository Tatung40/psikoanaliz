"""Only aggregate gates and deterministic mathematical total-score reference values."""
import base64,hashlib,json
from pathlib import Path
d=Path("validation-output/master/second_nrm_total");r=json.loads((d/"R_RAW.json").read_text());c=json.loads((d/"COMPARISON.json").read_text());assert c["passed"]
proof=dict(source_run=47701648714,passed=True,comparison=c,samples={m:r["fine"][m]for m in("1","3","15","85","127","170","255")},APIs=r["APIs"],conditional_known_item_only=True,no_participants=True,no_item_calibration=True,source_sha256={name:hashlib.sha256((d/name).read_bytes()).hexdigest()for name in("PYTHON_RAW.json","R_RAW.json","COMPARISON.json")})
b=json.dumps(proof,indent=2).encode();print("SECOND_NRM_PROOF_FILE="+json.dumps(dict(name="MASTER_SECOND_NRM_TOTAL_EVIDENCE.json",sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode())),flush=True)
