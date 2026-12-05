"""Bounded compute only. Workflow persists raw outputs BEFORE offline comparison."""
import concurrent.futures,datetime,json,os,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1]);mode=sys.argv[2];root.mkdir(parents=True,exist_ok=True)
clock=root/"CAMPAIGN_CLOCK.json"
if mode=="benchmark":
 if clock.exists():raise RuntimeError("Refusing duplicate campaign")
 clock.write_text(json.dumps(dict(start_epoch=time.time(),limit_seconds=1800)))
deadline=json.loads(clock.read_text())["start_epoch"]+1800
def one(name):
 d=root/name;d.mkdir(exist_ok=True);began=time.time()
 if(d/"EXECUTION.json").exists():raise RuntimeError("Refusing duplicate successful or failed reference")
 rec=dict(model=name,attempt=1,new_item_calibrations=0,Monte_Carlo=0)
 try:
  remaining=min(900,deadline-time.time())
  if remaining<=0:raise TimeoutError("Campaign budget exhausted; NOT EXECUTED")
  with(d/"python_stdout.log").open("w")as out,(d/"python_stderr.log").open("w")as err:
   z=subprocess.run([sys.executable,"validation/global_output_batch7/prepare.py",str(d),name],stdout=out,stderr=err,timeout=remaining)
  if z.returncode:raise RuntimeError("Python preparation process failed")
  py=json.loads((d/"Python.json").read_text())
  if not py.get("preflight"):raise RuntimeError("Native preflight refused: "+str(py.get("error","stationarity/conditioning/stability")))
  remaining=min(900-(time.time()-began),deadline-time.time())
  if remaining<=0:raise TimeoutError("Budget exhausted before R; NOT EXECUTED")
  rec["R_started"]=True
  with(d/"R_stdout.log").open("w")as out,(d/"R_stderr.log").open("w")as err:
   z=subprocess.run(["Rscript","validation/global_output_batch7/reference.R",str(d),name],stdout=out,stderr=err,timeout=remaining)
  rec.update(status="EXECUTED",R_returncode=z.returncode)
 except Exception as e:rec.update(status="FAILED_OR_NOT_EXECUTED",error=type(e).__name__+": "+str(e))
 rec["total_seconds"]=time.time()-began;(d/"EXECUTION.json").write_text(json.dumps(rec,indent=2)+"\n")
 return rec
if mode=="benchmark":print(json.dumps(one("Rasch")))
elif mode=="remaining":
 with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
  rows=list(pool.map(one,("2PL","PCM","GPCM","GRM")))
 (root/"CAMPAIGN.json").write_text(json.dumps(dict(total_seconds=time.time()-json.loads(clock.read_text())["start_epoch"],models=rows,new_item_calibrations=0,Monte_Carlo=0),indent=2))
else:raise ValueError(mode)
