import json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
def test_exact_historical_transitions_and_expanded_noninflation():
 from validation.global_output_closure.master_final_inventory import build
 d,changes,expanded=build()
 assert d["total_cells"]==699 and len(changes)==29
 assert d["counts_after"]=={"AVAILABLE AND VALIDATED":310,"AVAILABLE WITH LIMITED EVIDENCE":167,"REQUIRES NUMERICAL VALIDATION":48,"REQUIRES INFERENTIAL VALIDATION":101,"UNSUPPORTED RUNTIME":52,"METHODOLOGICALLY UNDEFINED":13,"NOT APPLICABLE":8}
 assert d["classification_corrections"]==14 and d["inferential_promotions"]==0
 assert expanded["qualified_scope_records"]==14 and expanded["independent_output_total"]is None
 assert len({c["stable_cell_id"]for c in d["cells"]})==699
 assert not d["platform_exhaustive"]
 assert all(c["before"]==c["after"]for c in d["cells"]if c["model"]=="TAM_four_facet_RSM")
def test_new_root_failures_not_overwritten_and_curve_failure_stays_withheld():
 initial=json.loads((ROOT/"validation/global_output_closure/MASTER_WLE_EVIDENCE.json").read_text())
 assert not initial["report"]["cases"]["M255_native_partial"]["passed"]
 newer=json.loads((ROOT/"validation/global_output_closure/MASTER_CANONICAL_ROOT_EVIDENCE.json").read_text())
 assert all(x["passed"]for x in newer["report"]["cases"].values())
 failed=json.loads((ROOT/"validation/global_output_closure/MASTER_PCM_CURVE_FAILURE.json").read_text())
 assert not failed["passed"]and failed["new_cells"]==0 and failed["HB"]["R_convergence"]==failed["SL"]["R_convergence"]==1
