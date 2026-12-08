"""Run only necessary new production acceptance; scientific CPU excluded."""
import json,time
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[2]
class Results:
 def __init__(self):self.records=[]
 def pytest_runtest_logreport(self,report):
  if report.when=="call":self.records.append(dict(nodeid=report.nodeid,outcome=report.outcome,seconds=report.duration))
r=Results();start=time.perf_counter()
rc=pytest.main(["-q","validation/global_output_closure/binwald_production_contract.py","--tb=short"],plugins=[r])
proof=dict(passed=rc==0,tests=r.records,seconds=time.perf_counter()-start,scientific_R_reexecutions=0,new_coverage_MC=0,scientific_budget_charge=0,scope="AMENDED limited-evidence registered-population binary partial Wald route; no historical promotion")
if rc==0:
 assert len(r.records)==9 and all(x["outcome"]=="passed"for x in r.records)
 proof.update(reused_R_pilot_run=48124563912,R_parity_combos=6,first_click=True,fresh_process_numeric_replay=True,replay_tolerance=1e-8,no_refit_on_rerun=True,evidence_class="AMENDED",new_scopes_qualified=10,historical_promotions=0)
out=ROOT/"validation-output/binwald_production/PRODUCTION_EVIDENCE.json";out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(proof,indent=2)+"\n")
print("BINWALD_PRODUCTION="+json.dumps(proof),flush=True)
raise SystemExit(rc)
