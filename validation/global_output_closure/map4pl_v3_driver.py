"""MAP4PL v3: reuse archived v1 native outputs; regenerate deterministic inputs; run corrective R reference; compare."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import validation.global_output_closure.map4pl_driver as V1
ROOT=Path("validation-output/map4pl_v3");D=ROOT/"item"
def prepare():
 n=json.loads((D/"NATIVE_EXECUTION.json").read_text());assert n["passed"]
 x=V1.data();x.to_csv(D/"data.csv",index=False)
 q,w=np.polynomial.hermite.hermgauss(61);pd.DataFrame(dict(theta=q*np.sqrt(2),weight=w/np.sqrt(np.pi))).to_csv(D/"integration.csv",index=False)
 a=json.loads((D/"Python_INFORMATION.json").read_text());assert np.array_equal(np.asarray(a["center"]),np.asarray(n["center"]))
 for f in("R_INFORMATION.json","R_OPTIM_RAW.json","R_CALIBRATION_DIAGNOSTICS.json"):
  p=D/f
  if p.exists():p.rename(D/("V1_"+f))
 print("MAP4PL_V3_PREPARE="+json.dumps(dict(reused_native_run=48161678952,center_sha=hashlib.sha256(np.asarray(n["center"]).tobytes()).hexdigest())),flush=True)
def run():
 import resource,time
 b=resource.getrusage(resource.RUSAGE_CHILDREN)
 r=V1.command(["Rscript","validation/global_output_closure/map4pl_reference_v3.R",str(D)],900,D/"R_v3.log")
 a=resource.getrusage(resource.RUSAGE_CHILDREN);ex=dict(R=r,R_attempted=True,CPU_seconds=a.ru_utime+a.ru_stime-b.ru_utime-b.ru_stime,Native="reused v1")
 V1.save(ROOT/"EXECUTION.json",ex);print("MAP4PL_V3_EXECUTION="+json.dumps(ex),flush=True)
if __name__=="__main__":
 V1.ROOT=ROOT;V1.D=D
 {"prepare":prepare,"run":run,"compare":lambda:V1.compare()}[sys.argv[1]]()
 if sys.argv[1]=="compare":
  for f in("R_SCORE_AUDIT.json",):
   p=D/f
   if p.exists():print("MAP4PL_V3_"+f.split(".")[0]+"="+p.read_text().replace("\n",""),flush=True)
