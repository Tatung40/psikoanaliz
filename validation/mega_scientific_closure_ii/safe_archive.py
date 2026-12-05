"""Publish only item/node-level information and compact gates; raw responses stay in original artifacts."""
import base64,hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);name=sys.argv[2];records={};manifest={}
allowed={"preflight","passed","passed_preflight","center","covariance","information","SE","score","score_per_person","condition","information_stability","stability","likelihood_identity","native_likelihood_identity","Jacobian_gap","center_drift","center_gap","free_coordinate_center_gap","full_probability_identity","full_coordinates","acceleration_identity","seconds","original_converged","new_item_calibrations","Monte_Carlo","calibration_parameter_gap","calibration_objective_gap","error","total_seconds","R_started","status","gates","SE_max","standardized_covariance_max","probability_max","new_native_calibrations","R_reference_attempted","new_R_calibrations","convergence","actual_mirt_converged","OptimInfo"}
for p in sorted(root.rglob("*")):
 if not p.is_file():continue
 b=p.read_bytes();relative=str(p.relative_to(root));manifest[relative]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 if p.name in("Python.json","Python_INFORMATION.json","R_INFORMATION.json","R_OPTIM_RAW.json","MEGAII_EXECUTION.json","EXECUTION.json"):
  try:
   d=json.loads(b);records[relative]={k:v for k,v in d.items()if k in allowed}
  except Exception:pass
summary=dict(schema=1,scope="Item/full joint information and aggregate diagnostics only; no response/person-score rows",records=records,raw_file_hash_manifest=manifest)
out=Path("validation-output/megaII")/(name+"_SAFE.json");out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(summary,indent=2)+"\n")
b64=base64.b64encode(out.read_bytes()).decode()
for i in range(0,len(b64),12000):print("MEGAII_SAFE_CHUNK="+json.dumps(dict(name=name,index=i//12000,data=b64[i:i+12000]),separators=(",",":")))
