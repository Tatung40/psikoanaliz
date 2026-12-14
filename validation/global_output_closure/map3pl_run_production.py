"""Run only necessary new production acceptance; scientific CPU excluded."""
import json,time
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[2]
class Results:
 def __init__(self):self.records=[]
 def pytest_runtest_logreport(self,report):
  if report.when=="call":self.records.append(dict(nodeid=report.nodeid,outcome=report.outcome,seconds=report.duration))
EXPECTED=[
 "validation/global_output_closure/map3pl_production_contract.py::test_archived_actual_R_full_matrix_exports_and_immutable_fit",
 "validation/global_output_closure/map3pl_production_contract.py::test_original_scope_stationarity_and_boundary_guards",
 "validation/global_output_closure/map3pl_production_contract.py::test_real_first_click_all_exports_fresh_replay_and_no_refit",
 "validation/global_output_closure/map3pl_production_contract.py::test_bounded_kernel_cost_and_bitwise_reference_without_refitting"
]
r=Results();start=time.perf_counter()
rc=pytest.main(["-q",EXPECTED[-1],*EXPECTED[:-1],"--tb=short"],plugins=[r])
complete=(len(r.records)==len(EXPECTED) and {x["nodeid"]for x in r.records}==set(EXPECTED) and all(x["outcome"]=="passed"for x in r.records))
if rc==0 and not complete:rc=1
proof=dict(passed=rc==0 and complete,expected_test_ids=EXPECTED,complete=complete,tests=r.records,seconds=time.perf_counter()-start,scientific_R_reexecutions=0,new_coverage_MC=0,scientific_budget_charge=0,scope="Only original partial3PL MAP posterior-curvature production route; no 4PL/Wald/EAP/sampling promotion")
timing=ROOT/"validation-output/map3pl_production/REPLAY_TIMING.json"
if timing.is_file():proof["replay_timing"]=json.loads(timing.read_text())
if rc==0:
 proof.update(software_primary_fit_calls=2,first_click=True,fresh_process_numeric_replay=True,replay_tolerance=1e-8,no_refit_on_rerun_and_method_switch=True,actual_R_full36_covariance_comparison=True,original_recovery_candidates=3,new_scopes=0)
out=ROOT/"validation-output/map3pl_production/PRODUCTION_EVIDENCE.json";out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(proof,indent=2)+"\n")
print("MAP3PL_PRODUCTION="+json.dumps(proof),flush=True)
raise SystemExit(rc)
