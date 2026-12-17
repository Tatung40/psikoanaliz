"""900 CPU-second aggregate experiment budget; no retries; raw failures preserved."""
import json,math,resource,subprocess,sys,time
from pathlib import Path
ROOT=Path.cwd();OUT=ROOT/"validation-output/four-numerical";OUT.mkdir(parents=True,exist_ok=True)
def used():
 c=resource.getrusage(resource.RUSAGE_CHILDREN);s=resource.getrusage(resource.RUSAGE_SELF)
 return c.ru_utime+c.ru_stime+s.ru_utime+s.ru_stime
start=used()
def launch(label,command,limit):
 before=used();wall=time.perf_counter()
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(limit,limit+1))
 rec=dict(label=label,cap_CPU_seconds=limit,command=command)
 try:
  with (OUT/(label+".log")).open("w")as log:
   p=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,preexec_fn=cap,timeout=limit*2+90)
  rec["returncode"]=p.returncode
 except subprocess.TimeoutExpired:rec["timed_out"]=True
 rec.update(CPU_seconds=used()-before,wall_seconds=time.perf_counter()-wall)
 (OUT/(label+"_EXECUTION.json")).write_text(json.dumps(rec,indent=2)+"\n")
 return rec.get("returncode")==0
if sys.argv[1]=="nrm":
 ok=launch("NRM_PYTHON",[sys.executable,"validation/four_numerical_grok/nominal.py"],45)
 if ok:ok=launch("NRM_R",["Rscript","validation/four_numerical_grok/nominal.R",str(OUT/"NRM")],60)
else:
 ok=launch("MNRM_NATIVE",[sys.executable,"validation/four_numerical_grok/native.py"],600)
 if ok:
  remaining=math.floor(900-(used()-start)-2)
  if remaining>0:ok=launch("MNRM_R",["Rscript","validation/global_output_closure/third_nominal_partial_reference.R","validation-output/mnrm3d_instance","NRM"],remaining)
 (OUT/"MNRM_BUDGET.json").write_text(json.dumps(dict(CPU_seconds=used()-start,cap_CPU_seconds=900,attempts=1,passed_processes=ok),indent=2)+"\n")
 if used()-start>900:ok=False
raise SystemExit(0 if ok else 1)
