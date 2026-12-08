"""Bounded child processes and aggregate-only comparison; no repeat of completed references."""
import json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
OUT=Path("validation-output/mnrm3d_instance");OUT.mkdir(parents=True,exist_ok=True)
def run(kind):
 before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter();cap_seconds=2400 if kind=="native"else 1500
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(cap_seconds,cap_seconds+1))
 command=[sys.executable,"validation/global_output_closure/mnrm3d_instance_native.py"]if kind=="native"else["Rscript","validation/global_output_closure/third_nominal_partial_reference.R",str(OUT),"NRM"]
 rec=dict(kind=kind,max_CPU_seconds=cap_seconds)
 try:
  with(OUT/(kind+"_REFERENCE.log")).open("w")as log:p=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,preexec_fn=cap,timeout=int(cap_seconds*1.5)+120)
  rec["returncode"]=p.returncode
 except subprocess.TimeoutExpired:rec["timed_out"]=True
 finally:
  after=resource.getrusage(resource.RUSAGE_CHILDREN);rec.update(CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.perf_counter()-start)
  (OUT/(kind+"_EXECUTION.json")).write_text(json.dumps(rec,indent=2)+"\n")
  print("MNRM3D_INSTANCE_EXECUTION="+json.dumps(rec),flush=True)
def compare():
 py=json.loads((OUT/"Python.json").read_text());r=json.loads((OUT/"R_INFORMATION.json").read_text())if(OUT/"R_INFORMATION.json").exists()else{}
 result=dict(passed=False,scope="New prospective instance partial ML pure3D N1050J12C4/GH15^3 (MNRM3D_INSTANCE_PROTOCOL.json); no coverage or independent R calibration claim",error=r.get("error"))
 if py.get("preflight")and r.get("passed_preflight"):
  a=np.asarray(py["covariance"]);b=np.asarray(r["covariance"]);s=np.sqrt(np.diag(b))
  se=float(np.max(abs(np.sqrt(np.diag(a))-s)));cov=float(np.max(abs(a-b)/(s[:,None]*s[None,:])))
  prob=float(np.max(abs(np.asarray(py["probability"])-np.transpose(np.asarray(r["probability"]),(1,0,2)))))
  gates=dict(SE=bool(np.all(abs(np.sqrt(np.diag(a))-s)<=1e-5+.001*abs(s))),stdcov=bool(cov<=.001),probability=bool(prob<=1e-10),
   center=bool(max(r["center_drift"],r["free_coordinate_center_gap"],np.max(abs(np.asarray(r["center"])-py["center"])))<=1e-12),
   Jacobian=bool(r["Jacobian_gap"]<=1e-8),score=bool(max(py["score_per_person"],r["score_per_person"])<=1e-5),
   conditioning=bool(max(py["condition"],r["condition"])<=1e8),Richardson=bool(max(py["information_stability"],r["information_stability"])<=.001),
   likelihood=bool(max(py["likelihood_identity"],r["likelihood_identity"])<=1e-6),
   contraction=bool(max(py["acceleration_identity"],r["acceleration_identity"])<=1e-8))
  result.update(passed=bool(all(gates.values())),gates=gates,max_SE_gap=se,max_standardized_covariance_gap=cov,max_probability_gap=prob)
 (OUT/"COMPARISON.json").write_text(json.dumps(result,indent=2)+"\n");print("MNRM3D_INSTANCE_COMPARISON="+json.dumps(result),flush=True)
if __name__=="__main__":
 if sys.argv[1]=="compare":compare()
 else:run(sys.argv[1])
