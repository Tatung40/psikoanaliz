"""Cached item/link-only proofs. No numerical experiments and no response/person publishing."""
import base64,hashlib,json,zlib
from pathlib import Path
root=Path("validation-output/master/second_pcm_newton")
r=json.loads((root/"R_NEWTON_RAW.json").read_text())
c=json.loads((root/"COMPARISON.json").read_text())
assert c["passed"] and all(v["passed"]for v in r["methods"].values())
allowed=("passed","gates","AB","objective","gradient_max","gradient_numeric_gap","Hessian_numeric_gap","implicit_Hessian_gap","physical_Jacobian_gap","condition","stability","Jacobian","covariance","SE","solver","Newton","old_failed_nlminb_convergence","old_plink_point")
proof=dict(source_run=47699085037,protocol="MASTER_SECOND_PCM_NEWTON_PROTOCOL.json",passed=True,comparison=c,R_CPU=r["CPU_seconds"],new_itemfits=0,MC=0,no_CI_claim=True,methods={k:{a:v[a]for a in allowed}for k,v in r["methods"].items()},source_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest()for n in("R_NEWTON_RAW.json","PYTHON_RAW.json","COMPARISON.json")})
out=Path("validation-output/master/second_safe");out.mkdir(parents=True,exist_ok=True)
(out/"MASTER_SECOND_PCM_CURVE_EVIDENCE.json").write_text(json.dumps(proof,indent=2))
archive=json.loads(Path("validation/mega_scientific_closure/U_RECOVERED_RAW.json").read_text())
key="partial_NRM_ML/NATIVE_FIT.json";rec=archive["files"][key]
raw=zlib.decompress(base64.b64decode(rec["zlib_base64"]));assert hashlib.sha256(raw).hexdigest()==rec["sha256"]
fit=json.loads(raw)
# Discovery is shapes/field names ONLY. No responses, theta, person scores or rows.
def shape(x):
 if isinstance(x,list):return dict(length=len(x),element=shape(x[0])if x else None)
 if isinstance(x,dict):return {k:shape(v)for k,v in x.items()if k in("model","parameters","slopes","intercepts","fit","model_name","n_items","n_categories","converged","log_likelihood","n_parameters","n_observations","n_iterations")}
 return type(x).__name__
print("SECOND_NRM_ITEM_SCHEMA="+json.dumps(dict(source_run=archive["source_run"],file_sha256=rec["sha256"],root_keys=list(fit),allowed_shapes=shape(fit))),flush=True)
p=out/"MASTER_SECOND_PCM_CURVE_EVIDENCE.json";b=p.read_bytes()
print("SECOND_SAFE_FILE="+json.dumps(dict(name=p.name,sha256=hashlib.sha256(b).hexdigest(),base64=base64.b64encode(b).decode())),flush=True)
