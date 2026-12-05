"""Fast actual evidence/scope guards; no fit/scoring/numerical reference repeats."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/"validation/mega_scientific_closure_ii"
def test_actual_five_cells_no_inference_or_partial_nominal_promotion():
 from validation.mega_scientific_closure_ii.inventory import build
 d,c=build();assert d["total_cells"]==699 and len(c)==5
 assert d["recovery_by_original_status"]=={"REQUIRES NUMERICAL VALIDATION":2,"UNSUPPORTED RUNTIME":3}
 assert not any("Wald"in x["cell_id"]or"MNRM3D_CFA|ML|partial"in x["cell_id"]for x in c)
 assert d["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101 and not d["platform_exhaustive"]and d["global_avoidable_withholding_count"]is None
def test_raw_references_and_negative_convergence_not_laundered():
 A=json.loads((HERE/"NOMINAL_INFORMATION.json").read_text());B=json.loads((HERE/"GRM_INFORMATION.json").read_text());E=json.loads((HERE/"GRM_EAP.json").read_text())
 assert A["models"]["NRM"]["passed"]and A["models"]["NRM"]["Python"]["full_coordinates"]==75
 assert B["models"]["partial_GRM_ML"]["passed"]
 assert B["negative_3PL"]["converged"]is False and B["negative_3PL"]["iterations"]==1000
 assert B["negative_GPCM"]["original_native_converged"]is False
 assert E["no_R_reexecution"]and E["models"]["GRM"]["gates"]["blank_suppressed"]
def test_unsupported_profiles_and_new_postprocess_without_fit():
 from core.irt_masked_univariate import _profile,SETTINGS
 import pytest
 assert _profile("GRM",False,"ML",(500,8),SETTINGS,4)["case"]=="GRM"
 for m in("GPCM","3PL"):
  with pytest.raises(ValueError):_profile(m,False,"ML",(500,8),SETTINGS,4)
 from core.academic_screen_results import POSTPROCESS
 assert"core.irt_mirt_3d_nominal_information"in POSTPROCESS
