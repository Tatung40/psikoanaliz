"""Fast scientific integrity guards; no fits/scoring/R."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/"validation/mega_scientific_closure_iii"
def test_preserved_computational_sources_and_old_gates():
 expected=json.loads((HERE/"PROTECTED_SOURCE_HASHES.json").read_text())
 expected["validation/mega_scientific_closure_iii/GPCM_INFORMATION.json"]="758537eac509ad60953799e7e45e7b64de5ecc02"
 for p,sha in expected.items():
  from validation.mirt_phase3.independent_audit.amendment import original_bytes
  b=original_bytes(ROOT,p);assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==sha,p
def test_failed_references_never_promoted_and_original_budget_retained():
 w=json.loads((HERE/"WLE_ROOT_AGGREGATE.json").read_text());assert not w["summary"]["passed"]and all(not r["passed"]for r in w["summary"]["cases"].values())
 m=json.loads((HERE/"MFRM_NONE_FAILURE.json").read_text());assert all(not r["raw"]["converged"]and r["raw"]["iterations"]==3000 for r in m["summary"].values())
 e=json.loads((HERE/"EXACT_INTERVAL_EVIDENCE.json").read_text());assert e["new_inventory_cells"]==0
 budget=json.loads((HERE/"CPU_LEDGER.json").read_text());assert budget["original_CPU_seconds"]==7200 and budget["reference_CPU_measured"]>=60.162 and budget["accounted_CPU_ceiling"]>=81
def test_actual_699_nonoverlapping_and_only_three_runtime_cells():
 from validation.mega_scientific_closure_iii.inventory import build
 d,changed=build()
 assert d["total_cells"]==699 and not d["platform_exhaustive"]and d["global_avoidable_withholding_count"]is None
 assert len(changed)==3 and {x["before"]for x in changed}=={"UNSUPPORTED RUNTIME"}
 assert {x["cell_id"]for x in changed}=={"IRT|GPCM|ML|other_regular_partial|"+s for s in("item_discrimination_SE","item_steps_SE","full_item_covariance")}
 assert d["counts_after"]["REQUIRES NUMERICAL VALIDATION"]==61 and d["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101
