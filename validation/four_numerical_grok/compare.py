"""Compare only after raw evidence archival. Never changes inventory or p-value gates."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path.cwd();OUT=ROOT/"validation-output/four-numerical"
report=dict(numerical_candidates_passed=[],original_cells_recovered=0,original699_changed=False)
try:
 py=json.loads((OUT/"NRM/PYTHON_RAW.json").read_text());r=json.loads((OUT/"NRM/R_RAW.json").read_text())
 result={}
 ids=["h699:5a6b67f30c2bc611151d","h699:fb58e213ab018a42055d"]
 for cond,cell in zip(("complete","partial"),ids):
  for source in (py,r):
   values=np.asarray(source["cases"][cond]["X2"],float)
   assert values.shape==(8,) and np.isfinite(values).all()
  gap=float(max(abs(np.asarray(py["cases"][cond]["X2"])-r["cases"][cond]["X2"])))
  gates=dict(R_X2=gap<=1e-8,score_identity=py["cases"][cond]["score_identity_gap"]<=1e-8,permutation=py["cases"][cond]["permutation_gap"]<=1e-8,archived_G2=py["cases"][cond]["G2_archive_gap"]<=1e-8,center=r["cases"][cond]["center_drift"]<=1e-12)
  result[cond]=dict(stable_cell_id=cell,gates=gates,R_discrepancy=gap,passed=all(gates.values()),estimand="Simple grouped multinomial Pearson/score statistic at frozen fitted probabilities; NOT nuisance-adjusted efficient NRM score or p-value certification.")
  if all(gates.values()):report["numerical_candidates_passed"].append(cell)
 report["NRM"]=result
except Exception as e:report["NRM"]=dict(passed=False,error=repr(e))
if sys.argv[1:]==["--nrm-only"]:
 assert (OUT/"NRM/R_RAW.json").is_file()
 for label in ("PYTHON","R"):
  record=json.loads((OUT/f"NRM_{label}_EXECUTION.json").read_text())
  assert record["returncode"]==0
  report[label+"_CPU_seconds"]=record["CPU_seconds"]
 report["PYTHON_CPU_reused"]=True
 (OUT/"NRM_COMPARISON.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
 print("NRM_COMPARISON="+json.dumps(report),flush=True)
 raise SystemExit(0 if report["numerical_candidates_passed"]==ids else 1)
try:
 p=ROOT/"validation-output/mnrm3d_instance"
 py=json.loads((p/"Python.json").read_text())
 if not py.get("preflight"):raise ValueError(py.get("error","Native prerequisite failed"))
 r=json.loads((p/"R_INFORMATION.json").read_text());assert r.get("passed_preflight"),r.get("error")
 C=np.asarray(py["covariance"]);R=np.asarray(r["covariance"]);rs=np.sqrt(np.diag(R))
 se=float(np.max(abs(np.sqrt(np.diag(C))-rs)));cov=float(np.max(abs(C-R)/np.outer(rs,rs)))
 prob=float(np.max(abs(np.asarray(py["probability"])-np.transpose(np.asarray(r["probability"]),(1,0,2)))))
 gates=dict(SE=bool(np.all(abs(np.sqrt(np.diag(C))-rs)<=1e-5+.001*abs(rs))),stdcov=cov<=.001,probability=prob<=1e-10,center=max(r["center_drift"],r["free_coordinate_center_gap"],max(abs(np.asarray(r["center"])-py["center"])))<=1e-12,Jacobian=r["Jacobian_gap"]<=1e-8,score=max(py["score_per_person"],r["score_per_person"])<=1e-5,conditioning=max(py["condition"],r["condition"])<=1e8,Richardson=max(py["information_stability"],r["information_stability"])<=.001,likelihood=max(py["likelihood_identity"],r["likelihood_identity"])<=1e-6,contraction=max(py["acceleration_identity"],r["acceleration_identity"])<=1e-8)
 report["MNRM"]=dict(gates={k:bool(v)for k,v in gates.items()},passed=bool(all(gates.values())),SE_max=se,standardized_covariance_gap=cov,probability_gap=prob)
 if all(gates.values()):report["numerical_candidates_passed"]+=["h699:a7e96ba1baf141f7e781","h699:5a2aa8815711a2d2f930"]
except Exception as e:report["MNRM"]=dict(passed=False,error=repr(e))
(OUT/"COMPARISON.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
print("FOUR_NUMERICAL_COMPARISON="+json.dumps(report),flush=True)
# Independent priority branches remain individually visible; failures cannot masquerade as CI PASS.
raise SystemExit(0 if len(report["numerical_candidates_passed"])==4 else 1)
