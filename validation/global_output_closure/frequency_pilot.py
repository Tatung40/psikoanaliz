"""New frequency-only R/cost pilot. No item fits, scoring or coverage confirmation."""
import json,os,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path("validation-output/master/frequency_pilot");ROOT.mkdir(parents=True,exist_ok=True)
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.item()if isinstance(x,np.generic)else x.tolist())+"\n")
def run():
 before=resource.getrusage(resource.RUSAGE_CHILDREN)
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(50,51))
 with(ROOT/"R.log").open("w")as f:
  try:
   r=subprocess.run(["Rscript","validation/global_output_closure/frequency_reference.R",str(ROOT)],stdout=f,stderr=subprocess.STDOUT,preexec_fn=cap,timeout=120);code=r.returncode
  except subprocess.TimeoutExpired:code=124
 after=resource.getrusage(resource.RUSAGE_CHILDREN)
 out=dict(returncode=code,CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+time.process_time(),new_item_calibrations=0)
 save(ROOT/"R_EXECUTION.json",out);print("FREQUENCY_R_EXECUTION="+json.dumps(out))
def compare():
 resource.setrlimit(resource.RLIMIT_CPU,(50,51))
 from core.equating_ctt import single_group,equate_groups
 from core.equating_shared_uncertainty import bootstrap_frequency_see
 raw=json.loads((ROOT/"RAW_REFERENCE.json").read_text());records={}
 common=None
 for name in("SG_linear","SG_equipercentile","EG_equipercentile"):
  p=raw["profiles"][name];z=dict(passed=False)
  try:
   assert"error"not in p,p.get("error")
   design,kind=p["design"],p["type"]
   args=dict(xy=np.asarray(raw["new_outer_counts"]["SG"]))if design=="SG"else dict(fx=np.asarray(raw["new_outer_counts"]["fx"]),fy=np.asarray(raw["new_outer_counts"]["fy"]))
   truth=single_group(np.asarray(raw["population"]["P"]),type=kind)["yx"]if design=="SG"else equate_groups(np.asarray(raw["population"]["fx"]),np.asarray(raw["population"]["fy"]),type=kind)["yx"]
   point=single_group(args["xy"],type=kind)["yx"]if design=="SG"else equate_groups(args["fx"],args["fy"],type=kind)["yx"]
   from validation.mega_scientific_closure.see_kernel import bootstrap_see
   values,se=bootstrap_see(p["draws"],design,kind)
   gaps=dict(point=float(np.max(abs(np.asarray(point)-p["point"]))),truth=float(np.max(abs(np.asarray(truth)-p["truth"]))),draw_points=float(np.max(abs(values-np.asarray(p["point_draws"]).T))),SEE=float(np.max(abs(se-p["SEE"]))))
   gates=dict(point=gaps["point"]<=1e-8,truth=gaps["truth"]<=1e-8,draw_points=gaps["draw_points"]<=1e-8,SEE=gaps["SEE"]<=1e-9,reps=len(values)==64,positive_SEE=bool(np.isfinite(se).all()and np.all(se>0)))
   z.update(gaps=gaps,gates=gates,passed=all(gates.values()))
   if z["passed"]:
    t=time.process_time()
    bench=bootstrap_frequency_see(design,kind,**args,seed=2026120757,draws=common if design=="SG"and common is not None else None)
    if name=="SG_linear":common=bench["draws"]
    point=single_group(args["xy"],type=kind)["yx"]if design=="SG"else equate_groups(args["fx"],args["fy"],type=kind)["yx"]
    z["production_per_outer_CPU_seconds"]=time.process_time()-t
    z["forecast_5000_single_N_CPU"]=1.5*z["production_per_outer_CPU_seconds"]*5000+120
  except Exception as e:z["error"]=str(e)
  records[name]=z
 execution=json.loads((ROOT/"R_EXECUTION.json").read_text())
 out=dict(schema=1,source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),profiles=records,CPU_seconds=execution["CPU_seconds"]+time.process_time(),new_item_calibrations=0,new_coverage_MC_datasets=0,development_study_clusters=1,R_bootstrap_estimator_replicates=192,passed=all(z["passed"]for z in records.values()),confirmation_executed=False)
 save(ROOT/"COMPARISON.json",out);print("FREQUENCY_PILOT_COMPARISON="+json.dumps(out))
 if not out["passed"]:raise SystemExit(1)
if __name__=="__main__":
 if sys.argv[1]=="run":run()
 elif sys.argv[1]=="compare":compare()
