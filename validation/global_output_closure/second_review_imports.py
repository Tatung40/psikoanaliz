"""Fixed-point current-source review. Never executes research scripts or analytical fits."""
import ast,collections,gzip,hashlib,json
from pathlib import Path
from tools.transitive_inventory import Audit,distributions,reconcile
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"validation-output/master/second_review";OUT.mkdir(parents=True,exist_ok=True)
audit=Audit(ROOT);result=audit.run();graph=collections.defaultdict(set)
for e in result["edges"]:graph[e["source"]].add(e["target"])
# Bound the actual production variable dispatcher and filesystem policy loader.
ui=(ROOT/"ui/irt_python_library_view.py").read_text()
assert "module='core.irt_polytomous_methods' if model in ('GRM','PCM','GPCM','NRM') else 'core.irt_binary_methods'"in ui
graph["ui.irt_python_library_view"].update(("core.irt_polytomous_methods","core.irt_binary_methods"))
policy=(ROOT/"ui/presentation.py").read_text();assert '.glob("*policy*.py")'in policy
targets=["core."+p.stem for p in sorted((ROOT/"core").glob("*policy*.py"))]
graph["ui.presentation"].update(targets)
production={n for n,p in audit.files.items()if p.relative_to(ROOT).parts[0]in("core","ui","pages","reports")or p.name=="app.py"};todo=list(production)
while todo:
 n=todo.pop()
 for child in graph[n]:
  if child not in production:production.add(child);todo.append(child)
def review(r):
 source=r["source"];expression=r.get("expression","");kind=r["kind"];reachable=source in production;path=audit.files.get(source)
 status=reason=None;bound=[]
 if source=="core.reproducible"and expression=="importlib.import_module(module)":
  status="TRUSTED_PYTHON_DISPATCH_BOUNDARY";reason="Current UI literal and finite conditional call sites are traced separately. This generic Python API is not itself a statistical certificate or uploaded-code executor."
 elif source=="ui.irt_python_library_view"and expression.startswith("public_call(module,"):
  status="FINITE_PRODUCTION_TARGETS_CLOSED";bound=["core.irt_polytomous_methods","core.irt_binary_methods"];reason="Exact current conditional assignment checked, both modules included in the fixed point."
 elif source=="ui.presentation"and"core.{f.stem}"in expression:
  status="FINITE_PRODUCTION_POLICY_GLOB_CLOSED";bound=targets;reason="Exact current core/*policy*.py set enumerated and included; no policy or 4PL restriction changed."
 elif"/tmp/irt/probe4.py"in expression:
  status="ARCHIVED_EPHEMERAL_REFERENCE_DEPENDENCY";reason="Historical reference script requires an external temporary file. Preserved, not executed, not repaired or promoted."
 elif"/home/claude/psikoanaliz"in expression:
  status="HISTORICAL_NONPORTABLE_INVOCATION_PATH";reason="Archived absolute checkout path; numeric evidence retained, no new portability or validation claim."
 elif source=="validation.equating.iterative_dependency_probe"and"runpy.run_path"in expression:
  status="CLI_PERTURBATION_RUNNER_ARGUMENT_BOUNDARY";reason="Explicit research CLI script=sys.argv[1], not production input; never invoked by this audit."
 elif source=="validation.parameter_uncertainty_h.runner"and"G_REFERENCE"in expression:
  status="PINNED_DEFAULT_WITH_EXPLICIT_REFERENCE_OVERRIDE";bound=["validation.parameter_uncertainty_h.frozen_g_runner"];reason="Archived reference harness default is a repository frozen copy; environment override remains an explicit reference boundary, not production certification."
 elif"spec_from_file_location"in expression and"validation/p1_4pl_score_perf/frozen_k.py"in expression:
  status="LITERAL_FROZEN_REFERENCE_FILE_CLOSED";bound=["validation.p1_4pl_score_perf.frozen_k"];reason="Literal repository target exists; legacy reference preserved, not executed or altered."
 elif source=="validation.global_output_batch3.item_covariance_compare"and"estimate_covariance.__module__"in expression:
  from mirt.estimation.standard_errors import estimate_covariance
  import importlib.metadata
  status="VERSIONED_EXTERNAL_API_BOUNDARY";bound=[estimate_covariance.__module__];reason="Actual installed mirt"+importlib.metadata.version("mirt")+" function module identified without estimation."
 elif kind in("path/code-execution binding risk","script-local import depends on invocation path","repository basename candidates require invocation-path adjudication"):
  if expression.startswith("exec("):
   status="GENERATED_TEST_CODE_EXECUTION_BOUNDARY";reason="Explicit test/research generated-code execution, not an analytical certificate."
  else:
   status="REPOSITORY_INVOCATION_PATH_BOUNDARY";reason="Static dependency targets/candidates included. CLI invocation context remains explicit; paths are not defects or certificates.";bound=r.get("candidates",[])
 else:
  status="OPEN_BINDING_REVIEW";reason="No unsupported assumption made."
 missing=[n for n in bound if n.startswith(("core.","validation."))and n not in audit.files]
 if missing:status="MISSING_REPOSITORY_TARGET"
 blocking=reachable and(status in("OPEN_BINDING_REVIEW","MISSING_REPOSITORY_TARGET","ARCHIVED_EPHEMERAL_REFERENCE_DEPENDENCY","HISTORICAL_NONPORTABLE_INVOCATION_PATH","PINNED_DEFAULT_WITH_EXPLICIT_REFERENCE_OVERRIDE","CLI_PERTURBATION_RUNNER_ARGUMENT_BOUNDARY"))
 return dict(**r,current_source_exists=path is not None,current_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()if path else None,production_reachable=reachable,disposition=status,reason=reason,finite_targets=bound,missing_targets=missing,blocking_production_review=blocking,confirmed_production_defect=False)
old=json.loads((ROOT/"validation/global_output_closure/MASTER_SECOND_TRANSITIVE_RISK_REVIEW.json").read_text())["dynamic_and_binding_risks"];assert len(old)==67
reviewed=[review(r)for r in old];current=[review(r)for r in result["dynamic_and_binding_risks"]]
summary=dict(original_risks_reviewed=len(reviewed),original_production_reachable=sum(x["production_reachable"]for x in reviewed),dispositions=dict(collections.Counter(x["disposition"]for x in reviewed)),blocking_current_production=[x for x in current if x["blocking_production_review"]],parse_errors=result["parse_errors"],files=result["visited_python_files"],edges=len(result["edges"]),rounds=result["fixed_point_rounds"],unvisited_resolved_targets=result["unvisited_resolved_targets"],candidates_are_defects=False,no_scientific_fits=True,no_R=True,no_4PL_research_execution=True,semantic_platform_exhaustive=False)
result["external_distributions"]=distributions(result["external_top_level_imports"]);result["reconciliation"]=reconcile(ROOT,result);result["production_dynamic_resolution"]=dict(policy_targets=targets,bounded_person_targets=["core.irt_polytomous_methods","core.irt_binary_methods"])
for name,value in(("DYNAMIC_IMPORT_REVIEW.json",dict(summary=summary,original67=reviewed,current=current)),("TRANSITIVE_INVENTORY.json",result),("SUMMARY.json",summary)):
 (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2))
print("SECOND_REVIEW_SUMMARY="+json.dumps(summary),flush=True)
assert not result["parse_errors"]and not result["unvisited_resolved_targets"]
