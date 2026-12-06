"""Archive explicit item-coordinate proofs only; never responses/person-score payloads."""
import base64,hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);out=Path(sys.argv[2])
allowed={"preflight","passed","center","covariance","information","SE","score","score_per_person","condition","information_stability","stability","likelihood_identity","common_logLik","common_logPrior","common_objective","Jacobian_gap","center_drift","center_gap","gates","SD_max","standardized_covariance_max","probability_max","calibration_parameter_gap","calibration_objective_gap","seconds","error","convergence","actual_mirt_converged","CPU_seconds","elapsed_seconds","new_R_calibration_attempts","new_joint_refinements","new_EM_fits","returncode","timed_out","success","message","iterations","original_EM_converged","original_EM_iterations","original_logLik","candidate_logLik","nondecreasing","new_R_fits","reason"}
models={};manifest={}
aggregate=json.loads((root/"PORT_AGGREGATE.json").read_text())
for d in sorted(root.glob("partial_*_ML")):
 rec={"passed":bool(aggregate[d.name]["passed"]),"gates":aggregate[d.name].get("gates",{}),"comparison":aggregate[d.name],"records":{}}
 for p in sorted(d.iterdir()):
  if not p.is_file():continue
  raw=p.read_bytes();manifest[str(p.relative_to(root))]={"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
  if p.name in ("Python_INFORMATION.json","R_INFORMATION.json","NATIVE_JOINT_RAW.json","NATIVE_JOINT_DECISION.json","PORT_EXECUTION.json","PORT_SKIPPED.json","R_CALIBRATION_DIAGNOSTICS.json"):
   v=json.loads(raw);rec["records"][p.name]={k:x for k,x in v.items()if k in allowed}
 fit_file=d/("NATIVE_REFINED_FIT.json"if(d/"NATIVE_REFINED_FIT.json").is_file()else"NATIVE_FIT.json")
 if fit_file.is_file()and rec["passed"]:
  payload=json.loads(fit_file.read_text());fields={"model","parameters","log_likelihood","aic","bic","n_parameters","n_observations","converged","n_iterations","latent_covariance","latent_mean"}
  import re
  def private_key(value):
   if isinstance(value,dict):return any(re.search(r"(^|_)(responses?|scores?|persons?|theta|abilities|data)(_|$)",str(k),re.I)or private_key(v)for k,v in value.items())
   if isinstance(value,list):return any(private_key(v)for v in value)
   return False
  saved={k:v for k,v in payload.items()if k in fields}
  assert not private_key(saved["model"])and not private_key(saved["parameters"])
  rec["archived_fit"]=saved
  rec["archived_fit_source"]=str(fit_file.relative_to(root))
 models[d.name]=rec
summary={"schema":1,"scope":"Explicit item parameter/full covariance and aggregate gates only; raw observed rows remain in Actions","models":models,"raw_file_hash_manifest":manifest,"original_protocol":"09a874815f89207fc6adbc4ca51c90405061c2ce","Monte_Carlo":0}
out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
b=base64.b64encode(out.read_bytes()).decode()
for i in range(0,len(b),10000):print("MEGAIII_ITEM_ONLY_CHUNK="+json.dumps(dict(index=i//10000,data=b[i:i+10000]),separators=(",",":")))
