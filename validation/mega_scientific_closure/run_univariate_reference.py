"""Zero native refits. One independent R optimization per eligible saved native point."""
import concurrent.futures,json,subprocess,time,traceback,sys
from pathlib import Path
ROOT=Path("validation-output/mega/univariate");DEADLINE=1796491584.
def one(d):
 rec=dict(case=d.name,new_native_calibrations=0,R_reference_attempted=False)
 try:
  p=json.loads((d/"Python_INFORMATION.json").read_text());assert p["preflight"],"Native observed-data information/stationarity prerequisite failed"
  remaining=min(600,DEADLINE-time.time());assert remaining>0
  started=time.perf_counter();rec["R_reference_attempted"]=True
  with(d/"R_REFERENCE.log").open("w")as log:subprocess.run(["Rscript","validation/mega_scientific_closure/univariate_reference.R",str(d)],stdout=log,stderr=subprocess.STDOUT,timeout=remaining,check=True)
  rec.update(seconds=time.perf_counter()-started,actual_R_calibration=int((d/"R_OPTIM_RAW.json").is_file()))
 except Exception:rec["error"]=traceback.format_exc()
 (d/"R_EXECUTION.json").write_text(json.dumps(rec,indent=2)+"\n");return rec
dirs=[p for p in ROOT.iterdir()if p.is_dir()and(not sys.argv[1:]or p.name in sys.argv[1:])]
with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:results=list(pool.map(one,dirs))
(ROOT/"R_EXECUTIONS.json").write_text(json.dumps(results,indent=2)+"\n");print("MEGA_UNIV_R_EXECUTIONS="+json.dumps(results))
