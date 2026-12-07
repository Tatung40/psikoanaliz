"""One new analytic-score R mechanism; reuse original actual native fit and information."""
import hashlib,json,os,resource,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"validation-output/master/third_3pl";CASE="partial_3PL_ML"
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
def prepare():
 src=ROOT/"validation-output/third_old"/CASE;OUT.mkdir(parents=True,exist_ok=True);hashes={}
 for name in ("CONFIG.json","data.csv","integration.csv","NATIVE_FIT.json","NATIVE_EXECUTION.json","Python_INFORMATION.json"):
  b=(src/name).read_bytes();hashes[name]=hashlib.sha256(b).hexdigest();(OUT/name).write_bytes(b)
 cfg=read(OUT/"CONFIG.json");native=read(OUT/"NATIVE_EXECUTION.json");info=read(OUT/"Python_INFORMATION.json")
 assert cfg["case"]=="3PL"and cfg["estimation"]=="ML"and cfg["N"]==3000 and cfg["J"]==12
 assert cfg["settings"]==dict(max_iter=1000,tol=1e-8,n_quadpts=61)
 assert native["calibration_completed"]and native["converged"]and info["preflight"]
 v=np.asarray(info["center"]);assert len(v)==36
 assert np.all((v[:12]>.1001)&(v[:12]<4.9999))and np.all(abs(v[12:24])<5.9999)
 assert np.all((v[24:]>.0001)&(v[24:]<.4999))
 assert info["score_per_person"]<=1e-5 and info["condition"]<=1e8 and info["information_stability"]<=.001
 write(OUT/"SOURCE_MANIFEST.json",dict(original_run=47541868939,profile=CASE,files=hashes,new_native_calibrations=0,old_R_results_copied=False))
def run():
 before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter()
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(410,411))
 result=dict(reference_attempted=True,original_budget_reservation_seconds=420,prior_R_CPU_seconds=9.422717,resumed_process_CPU_limit_seconds=410,new_native_calibrations=0)
 try:
  with(OUT/"R_REFERENCE.log").open("w")as log:
   proc=subprocess.run(["Rscript","validation/global_output_closure/third_3pl_reference.R",str(OUT)],stdout=log,stderr=subprocess.STDOUT,timeout=480,preexec_fn=cap)
  result["returncode"]=proc.returncode
 except subprocess.TimeoutExpired:result["timed_out"]=True
 finally:
  after=resource.getrusage(resource.RUSAGE_CHILDREN)
  result.update(CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.perf_counter()-start,
   optimizer_result_persisted=(OUT/"R_OPTIM_RAW.json").exists())
  write(OUT/"EXECUTION.json",result);print("THIRD_3PL_EXECUTION="+json.dumps(result),flush=True)
def compare():
 py=read(OUT/"Python_INFORMATION.json");r=read(OUT/"R_INFORMATION.json")if(OUT/"R_INFORMATION.json").exists()else dict(passed=False,error="No completed R information; preserve execution outcome")
 result=dict(passed=False,scope="Exact registered partial ML profile; no Wald/coverage claim",reference_error=r.get("error"))
 if r.get("passed"):
  a=np.asarray(py["covariance"]);b=np.asarray(r["covariance"]);s=np.sqrt(np.diag(b))
  se=float(np.max(abs(np.sqrt(np.diag(a))-s)));cov=float(np.max(abs(a-b)/(s[:,None]*s[None,:])))
  prob=float(np.max(abs(np.asarray(py["probability"])-np.transpose(np.asarray(r["probability"]),(1,0,2)))))
  gates=dict(SE=bool(np.all(abs(np.sqrt(np.diag(a))-s)<=1e-5+.001*abs(s))),
   standardized_covariance=bool(cov<=.001),probability=bool(prob<=1e-10),
   center=bool(max(r["center_gap"],r["center_drift"],np.max(abs(np.asarray(r["center"])-py["center"])))<=1e-12),
   Jacobian=bool(r["Jacobian_gap"]<=1e-8),score=bool(r["score"]<=1e-5),
   condition=bool(r["condition"]<=1e8),stability=bool(r["stability"]<=.001),
   calibration_parameter=bool(r["calibration_parameter_gap"]<=.001),calibration_objective=bool(r["calibration_objective_gap"]<=.001))
  result.update(passed=bool(all(gates.values())),gates=gates,max_SE_gap=se,max_standardized_covariance_gap=cov,max_probability_gap=prob)
 write(OUT/"COMPARISON.json",result);print("THIRD_3PL_COMPARISON="+json.dumps(result),flush=True)
if __name__=="__main__":{"prepare":prepare,"run":run,"compare":compare}[sys.argv[1]]()
