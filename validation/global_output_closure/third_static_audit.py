"""Read existing canonical candidates and archived prerequisites; no numerical calculation."""
import ast,base64,gzip,hashlib,json,zlib
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/"validation/global_output_closure"
OUT=ROOT/"validation-output/master/third_audit"
def sha(b):return hashlib.sha256(b).hexdigest()
def run():
 OUT.mkdir(parents=True,exist_ok=True)
 path="validation/global_output_closure/MASTER_SECOND_PLATFORM_SOURCE_INVENTORY.json.gz"
 raw=(ROOT/path).read_bytes()
 manifest=json.loads((HERE/"MASTER_SECOND_CANONICAL_ARCHIVE.json").read_text())
 assert sha(raw)==manifest["files"][path]["sha256"],"Original canonical source bytes changed"
 data=json.loads(gzip.decompress(raw));candidates=data["source_candidates"]
 assert len(candidates)==2530 and len({c["id"]for c in candidates})==2530
 modules={m["path"]:m for m in data["modules"]}
 roots={};records=[]
 containers={"tables","metadata","Summary","Parameters","components","coefficients"}
 protocol={"passed","CERTIFIED","certified","status","scope","reason","evidence","warning","error","message","limitations"}
 rendering={"figure","figures","plot","plots","chart","charts","image","images"}
 cache={"cache","cache_key","key","fingerprint","settings","config","configuration","signature","data_hash","source_hash"}
 for c in candidates:
  p=c["source"]
  if p not in roots:
   b=(ROOT/p).read_bytes()
   assert sha(b)==modules[p]["sha256"],"Candidate module changed: "+p
   tree=ast.parse(b)
   roots[p]=(tree,{n.lineno:n for n in ast.walk(tree)})
  tree,byline=roots[p];node=byline.get(c["line"])
  # AST line numbers can coincide; inspect every declaration on that line.
  nodes=[n for n in ast.walk(tree)if getattr(n,"lineno",None)==c["line"]]
  key=c["output_key"]
  verified=any(isinstance(n,ast.Constant)and n.value==key for parent in nodes for n in ast.walk(parent))
  fs=[n for n in ast.walk(tree)if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))and n.lineno<=c["line"]<=n.end_lineno]
  deepest=min(fs,key=lambda n:n.end_lineno-n.lineno).name if fs else "<module>"
  norm=key.lower()
  disposition=("container_not_independent_output"if key in containers else
    "validity_or_control_metadata"if norm in protocol else
    "rendering_wrapper_requires_underlying_estimand"if norm in rendering else
    "cache_or_input_metadata"if norm in cache else
    "analytical_or_internal_field_requires_manual_scope_review")
  records.append(dict(candidate_id=c["id"],source=p,line=c["line"],declared_function=c["function"],actual_innermost_function=deepest,
    output_key=key,declaration_verified=verified,source_sha256=modules[p]["sha256"],
    source_semantic_disposition=disposition,scientific_status="NOT_ADJUDICATED_BY_STATIC_AUDIT",
    confirmed_defect=False,certification_promoted=False))
 assert all(r["declaration_verified"]for r in records),"Missing literal declaration"
 # Falsification guards: neither control keys nor wrapper keys become scientific cells.
 assert not any(r["certification_promoted"]or r["confirmed_defect"]for r in records)
 (OUT/"SOURCE_CANDIDATE_AUDIT.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n")
 u=json.loads((ROOT/"validation/mega_scientific_closure/U_ORIGINAL_RAW.json").read_text())
 archived={}
 for name in ("partial_3PL_ML","partial_3PL_MAP","link_3PL_ML_A","link_3PL_ML_B"):
  files=u["profiles"][name]["files"];entry={}
  for filename in ("CONFIG.json","NATIVE_EXECUTION.json","Python_INFORMATION.json","R_INFORMATION.json","R_EXECUTION.json"):
   if filename not in files:continue
   m=files[filename];b=zlib.decompress(base64.b64decode(m["zlib_base64"]))
   assert len(b)==m["bytes"]and sha(b)==m["sha256"]
   obj=json.loads(b)
   if filename=="Python_INFORMATION.json":
    entry[filename]={k:obj.get(k)for k in("preflight","score_per_person","condition","information_stability","common_logLik")}
   elif filename=="CONFIG.json":
    entry[filename]={k:obj.get(k)for k in("case","estimation","N","J","settings","prior")}
   else:
    entry[filename]={k:obj.get(k)for k in("converged","calibration_completed","passed","error","seconds","n_iterations","R_reference_attempted")}
  archived[name]=entry
 (OUT/"ARCHIVED_3PL_PREREQUISITES.json").write_text(json.dumps(archived,indent=2)+"\n")
 summary=dict(schema=1,canonical_source_sha256=sha(raw),audited_candidates=len(records),verified_literal_declarations=sum(r["declaration_verified"]for r in records),
  source_modules_verified=len(roots),dispositions=dict(Counter(r["source_semantic_disposition"]for r in records)),
  function_attribution_differences=sum(r["declared_function"]!=r["actual_innermost_function"]for r in records),
  confirmed_defects=0,new_certifications=0,scientific_computation_seconds=0,
  semantic_scientific_review_complete=False,platform_exhaustive=False,
  warning="Static declaration verification and provisional classification are not scientific output certification or a platform total.",
  artifacts={p.name:dict(sha256=sha(p.read_bytes()),bytes=p.stat().st_size)for p in OUT.glob("*.json")})
 (OUT/"SUMMARY.json").write_text(json.dumps(summary,indent=2)+"\n")
 print("THIRD_AUDIT_SUMMARY="+json.dumps(summary),flush=True)
 print("THIRD_3PL_PREREQUISITES="+json.dumps(archived),flush=True)
if __name__=="__main__":run()
