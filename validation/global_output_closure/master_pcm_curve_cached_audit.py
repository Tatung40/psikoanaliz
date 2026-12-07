"""Read completed new linking references only; no optimizer or derivatives."""
import json,base64,hashlib
from pathlib import Path
root=Path("validation-output/master/pcm_curve");r=json.loads((root/"R_RAW.json").read_text())
summary={m:{k:v for k,v in p.items()if k not in ("Jacobian","covariance","probability")}for m,p in r["methods"].items()}
summary["CPU_seconds"]=r["CPU_seconds"];print("MASTER_PCM_CURVE_RECORDED="+json.dumps(summary))
for name in ("R_RAW.json","PYTHON_RAW.json","COMPARISON.json"):
 p=root/name;b=p.read_bytes();print("MASTER_PCM_CURVE_ARCHIVE="+json.dumps(dict(name=name,sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode())))
