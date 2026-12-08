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
rc=pytest.main(["-q","validation/global_output_closure/link3pl_production_contract.py","--tb=short"],plugins=[r])
proof=dict(passed=rc==0,tests=r.records,seconds=time.perf_counter()-start,scientific_R_reexecutions=0,new_coverage_MC=0,scientific_budget_charge=0,scope="Matched independent complete 3PL HB/SL link SE/covariance numerical route (N6000/J8); no CI")
if rc==0:
 assert len(r.records)==4 and all(x["outcome"]=="passed"for x in r.records)
 proof.update(reused_R_run=48165692094,new_R=0,original_recovery_candidates=6,new_scopes=0)
out=ROOT/"validation-output/link3pl_production/PRODUCTION_EVIDENCE.json";out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(proof,indent=2)+"\n")
print("LINK3PL_PRODUCTION="+json.dumps(proof),flush=True)
raise SystemExit(rc)
