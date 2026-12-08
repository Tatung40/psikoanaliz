"""Bound and account exactly one cached item-only score audit."""
import json,os,resource,subprocess,sys,time
from pathlib import Path
ROOT=Path("validation-output/link3pl_kkt");SAFE=ROOT/"item_raw";SAFE.mkdir(parents=True,exist_ok=True)
def cpu():
 r=resource.getrusage(resource.RUSAGE_CHILDREN);return time.process_time()+r.ru_utime+r.ru_stime
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
if sys.argv[1]=="run":
 ex=dict(new_Native_fits=0,new_R_calibrations=0,new_MC=0,CPU_reservation=30,source=os.getenv("GITHUB_SHA"),run=os.getenv("GITHUB_RUN_ID"));start=time.perf_counter()
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(20,21))
 try:
  with(ROOT/"worker.log").open("w")as log:p=subprocess.run([sys.executable,"validation/global_output_closure/link3pl_kkt_worker.py"],stdout=log,stderr=subprocess.STDOUT,timeout=60,preexec_fn=cap)
  ex["returncode"]=p.returncode
 except subprocess.TimeoutExpired:ex["timed_out"]=True
 finally:
  ex.update(CPU_seconds=cpu(),wall_seconds=time.perf_counter()-start);write(SAFE/"EXECUTION.json",ex);print("LINK3PL_KKT_EXECUTION="+json.dumps(ex),flush=True)
else:
 ex=json.loads((SAFE/"EXECUTION.json").read_text());out=dict(certified_cells=0,numerical_equivalence_claim=False,global_optimality_claim=False,old_failure_preserved=True)
 if ex.get("returncode")==0:
  raw=json.loads((SAFE/"KKT_RAW.json").read_text());checked=raw["likelihood_identity"]<=1e-6 and all(r["FD_step_gap"]<=1e-6 and r["analytic_FD_gap"]<=1e-6 for r in raw["active_bounds"])
  positive=checked and any(r["analytic_inward_score_per_person"]>1e-5 and min(r["feasible_FD_scores_per_person"])>1e-5 for r in raw["active_bounds"])
  out.update(audit_completed=True,derivative_agreement=checked,active_bounds=raw["active_bounds"],free_score_max_per_person=raw["free_score_max_per_person"],positive_inward_score=positive,interpretation="Feasible ascent: archived EM boundary endpoint fails constrained stationarity; genuinely new joint continuation can be preregistered"if positive else"Audit does not justify this boundary-escape route; no fit retry. Local KKT evidence is not a global impossibility theorem.")
 else:out.update(audit_completed=False,error="Bounded audit incomplete; no retry")
 out["CPU_seconds"]=ex["CPU_seconds"]+cpu();write(ROOT/"SUMMARY.json",out);print("LINK3PL_KKT_SUMMARY="+json.dumps(out),flush=True)
