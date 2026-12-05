"""Fast scientific release contracts; no calibration/scoring/reference repetition."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/"validation/mega_scientific_closure"
def test_actual_generated_census_reuses699_and_does_not_promote_inference():
 from validation.mega_scientific_closure.inventory import build
 d,changes=build();stored=json.loads((HERE/"INVENTORY.json").read_text())
 assert d==stored
 assert d["total_cells"]==699 and d["platform_exhaustive"]is False and d["global_avoidable_withholding_count"]is None
 assert d["counts_before"]=={"AVAILABLE AND VALIDATED":310,"AVAILABLE WITH LIMITED EVIDENCE":81,"REQUIRES NUMERICAL VALIDATION":97,"REQUIRES INFERENTIAL VALIDATION":101,"UNSUPPORTED RUNTIME":75,"METHODOLOGICALLY UNDEFINED":13,"NOT APPLICABLE":22}
 assert d["new_limited_cells"]==len(changes)==49
 assert d["recovery_by_original_status"]=={"REQUIRES NUMERICAL VALIDATION":34,"UNSUPPORTED RUNTIME":15}
 assert d["counts_after"]["AVAILABLE AND VALIDATED"]==310 and d["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101
 assert all(c["after"]=="AVAILABLE WITH LIMITED EVIDENCE"for c in changes)
def test_all_passing_profiles_are_actual_R_evidence_with_original_gates():
 B=json.loads((HERE/"B_EVIDENCE.json").read_text());assert len(B["models"])==11 and all(v["passed"]and all(v["gates"].values())for v in B["models"].values())
 U=json.loads((HERE/"U_EVIDENCE.json").read_text());assert not U["models"]["partial_3PL_MAP"]["passed"]and not U["models"]["partial_3PL_ML"]["passed"]and not U["models"]["partial_GRM_ML"]["passed"]and not U["models"]["partial_GPCM_ML"]["passed"]
 assert U["models"]["partial_PCM_ML"]["passed"]and U["models"]["partial_NRM_ML"]["passed"]
def test_scientific_primary_producers_and_postprocessing_stay_distinct():
 from core.academic_screen_results import primary
 assert primary(dict(module="core.irt_masked_univariate",function="fit_partial"))
 assert primary(dict(module="core.equating_link_uncertainty",function="link"))
 assert not primary(dict(module="core.irt_masked_univariate",function="curvature"))
 assert not primary(dict(module="core.equating_link_uncertainty",function="sampling_packet"))
def test_original_negative_evidence_and_WLE_gates_unchanged():
 p=json.loads((ROOT/"validation/global_output_batch2/WLE_AGGREGATE.json").read_text())
 assert not p["cases"]["M255_fixed"]["passed"]and p["cases"]["M255_fixed"]["R_refusal_count"]==3
 assert not any(c["after"]=="AVAILABLE AND VALIDATED"for c in json.loads((HERE/"INVENTORY.json").read_text())["cells"]if c["module"]=="MIRT"and c["estimator"]=="WLE")

def test_three_dimensional_pair_correlation_does_not_borrow_full_joint_scope(monkeypatch):
 from validation.mega_scientific_closure.production_contract import archived
 from core.irt_masked_joint_information import enrich
 import validation.mega_scientific_closure.information as kernel
 out=archived("PCM_3");out["correlated"]=True
 def forbidden(*a,**kw):raise AssertionError("An unmatched latent free mask must be refused before information evaluation")
 monkeypatch.setattr(kernel,"evaluate",forbidden)
 assert "Joint_parameter_SD"not in enrich(out,dict(metadata={},tables={}))["tables"]
