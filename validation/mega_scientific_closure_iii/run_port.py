
import json,subprocess,time,resource,sys
from pathlib import Path
root=Path("validation-output/megaIII/scalar");case=sys.argv[1];d=root/case
cfg=json.loads((d/"CONFIG.json").read_text())
info=d/"Python_INFORMATION.json"
eligible=info.exists()and json.loads(info.read_text()).get("preflight")is True
if not eligible:
 (d/"PORT_SKIPPED.json").write_text(json.dumps(dict(reason="Native stationarity/information prerequisite not passed; no R calibration attempted",new_R_fits=0)))
else:
 c0=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.monotonic();code=None;timeout=False
 try:
  with(d/"PORT_stdout.log").open("w")as so,(d/"PORT_stderr.log").open("w")as se:
   p=subprocess.run(["Rscript",str(root/"REFERENCE_PORT.R"),str(d)],stdout=so,stderr=se,timeout=360);code=p.returncode
 except subprocess.TimeoutExpired:timeout=True
 c1=resource.getrusage(resource.RUSAGE_CHILDREN)
 (d/"PORT_EXECUTION.json").write_text(json.dumps(dict(returncode=code,timed_out=timeout,elapsed_seconds=time.monotonic()-t,CPU_seconds=c1.ru_utime+c1.ru_stime-c0.ru_utime-c0.ru_stime,new_R_calibration_attempts=1,old_failed_optim_EM_not_repeated=True)))
