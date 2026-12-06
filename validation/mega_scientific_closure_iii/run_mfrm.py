
import json,subprocess,time,resource
from pathlib import Path
import pandas as pd
from core import mfrm as M
root=Path("validation-output/megaIII/mfrm");root.mkdir(parents=True,exist_ok=True)
for case in ("four_facet","interaction_bias"):
 d=root/case;d.mkdir(exist_ok=True)
 src=pd.read_csv(Path("examples/mfrm")/(case+".csv"))
 data,report=M.prepare(src,"person_id","item_id","rater_id","score",("task_id",)if case=="four_facet"else())
 data.to_csv(d/"long.csv",index=False)
 t=time.monotonic();c0=resource.getrusage(resource.RUSAGE_CHILDREN);status=None
 try:
  with(d/"stdout.log").open("w")as so,(d/"stderr.log").open("w")as se:
   p=subprocess.run(["Rscript","validation/mega_scientific_closure_iii/mfrm_none.R",str(d),case],stdout=so,stderr=se,timeout=60);status=p.returncode
 except subprocess.TimeoutExpired:
  (d/"TIMEOUT.json").write_text(json.dumps(dict(seconds=60,old_gates_unchanged=True,attempt_not_retried=True)))
 c1=resource.getrusage(resource.RUSAGE_CHILDREN)
 (d/"EXECUTION.json").write_text(json.dumps(dict(returncode=status,CPU_seconds=c1.ru_utime+c1.ru_stime-c0.ru_utime-c0.ru_stime,elapsed_seconds=time.monotonic()-t,scientific_calibration_attempts=1)))
