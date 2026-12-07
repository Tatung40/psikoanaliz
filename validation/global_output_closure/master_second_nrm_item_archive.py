"""Recover approved item-only NRM coefficients from already completed fit. No calculations."""
import base64,hashlib,json,zlib
from pathlib import Path
a=json.loads(Path("validation/mega_scientific_closure/U_RECOVERED_RAW.json").read_text());rec=a["files"]["partial_NRM_ML/NATIVE_FIT.json"]
b=zlib.decompress(base64.b64decode(rec["zlib_base64"]));assert hashlib.sha256(b).hexdigest()==rec["sha256"];raw=json.loads(b)
allowed=("model","log_likelihood","aic","bic","n_parameters","n_observations","converged","n_iterations")
fit={k:raw[k]for k in allowed};fit["parameters"]={k:raw["parameters"][k]for k in("slopes","intercepts")}
assert set(fit["parameters"])=={"slopes","intercepts"}and fit["model"]["n_items"]==8 and all(len(row)==4 for row in fit["parameters"]["slopes"])
p=dict(source_run=a["source_run"],source_file_sha256=rec["sha256"],fit=fit,no_person_or_response_rows=True,scope="Existing partial NRM ML item point; not a new complete-data calibration or universal evidence")
data=json.dumps(p,indent=2).encode();print("SECOND_NRM_ITEM_FILE="+json.dumps(dict(name="MASTER_SECOND_NRM_ITEM_POINT.json",sha256=hashlib.sha256(data).hexdigest(),base64=base64.b64encode(data).decode())),flush=True)
