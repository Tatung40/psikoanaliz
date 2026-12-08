"""Isolated bounded independent R SLSQP; reuse archived Native fit, no refit."""
import hashlib,json,os,resource,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"validation-output/recovery3pl"
D=OUT/"work/partial_3PL_ML"
SAFE=OUT/"item_raw"
def read(p):return json.loads(p.read_text())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def cpu(): 
 r=resource.getrusage(resource.RUSAGE_CHILDREN)
 return time.process_time()+r.ru_utime+r.ru_stime
def run():
 SAFE.mkdir(parents=True,exist_ok=True);D.mkdir(parents=True,exist_ok=True)
 t=time.perf_counter();result=dict(new_Native_fits=0,new_R_calibration_attempts=0,new_MC=0,reservation_CPU_seconds=140,no_retry=True)
 try:
  proof=read(ROOT/"validation/mega_scientific_closure_iii/THREEPL_FAILURE.json")
  matches=list((ROOT/"validation-output/archived3pl").rglob("partial_3PL_ML/CONFIG.json"))
  assert len(matches)==1,len(matches)
  src=matches[0].parent;hashes={}
  for n in ("CONFIG.json","data.csv","integration.csv","Python_INFORMATION.json","NATIVE_FIT.json","NATIVE_EXECUTION.json","R_JACOBIAN.json"):
   b=(src/n).read_bytes();h=hashlib.sha256(b).hexdigest()
   assert h==proof["raw_file_hash_manifest"]["partial_3PL_ML/"+n]["sha256"],n
   (D/n).write_bytes(b);hashes[n]=h
  cfg=read(D/"CONFIG.json");py=read(D/"Python_INFORMATION.json");native=read(D/"NATIVE_EXECUTION.json")
  assert cfg["case"]=="3PL" and cfg["estimation"]=="ML" and cfg["N"]==3000 and cfg["J"]==12
  assert cfg["settings"]==dict(max_iter=1000,tol=1e-8,n_quadpts=61)
  assert native["calibration_completed"] and native["converged"] and py["preflight"]
  assert py["score_per_person"]<=1e-5 and py["condition"]<=1e8 and py["information_stability"]<=.001
  assert py["center"]==proof["models"]["partial_3PL_ML"]["records"]["Python_INFORMATION.json"]["center"]
  write(SAFE/"SOURCE_MANIFEST.json",dict(archive_run=47605497231,archive_artifact=15969586653,hashes=hashes,source=os.getenv("GITHUB_SHA"),Native_refit=False,Jacobian_and_gradient_proofs_reused=True))
  def cap():resource.setrlimit(resource.RLIMIT_CPU,(120,121))
  # Reuse completed independent R calibration; no optimizer rerun.
  prior=ROOT/"validation-output/recovery3pl_prior"
  shutil.copyfile(prior/"R_OPTIM_RAW.json",D/"R_OPTIM_RAW.json")
  old=read(D/"R_OPTIM_RAW.json")
  assert old["convergence"]==0,old
  result["new_R_calibration_attempts"]=0
  result["reused_calibration_run"]=48014294883
  with(D/"R_stdout.log").open("w")as log:
   p=subprocess.run(["Rscript","validation/global_output_closure/recovery3pl_information.R",str(D)],stdout=log,stderr=subprocess.STDOUT,timeout=150,preexec_fn=cap)
  result["returncode"]=p.returncode
 except subprocess.TimeoutExpired:result["timed_out"]=True
 except Exception as e:result["technical_error"]=repr(e)
 finally:
  result.update(CPU_seconds=cpu(),wall_seconds=time.perf_counter()-t,source=os.getenv("GITHUB_SHA"),run=os.getenv("GITHUB_RUN_ID"))
  # Explicit item-only allowlist. CONFIG, data, masks, and stdout never uploaded.
  for n in ("R_VERSIONS.json","R_DIRECT_API.json","R_JACOBIAN.json","ANALYTIC_GRADIENT_REUSE.json","R_OPTIM_RAW.json","R_RAW_HESSIANS.json","R_RAW_COVARIANCE.json","R_INFORMATION.json","R_INFORMATION_API.json","R_CALIBRATION_DIAGNOSTICS.json"):
   if(D/n).exists():shutil.copyfile(D/n,SAFE/n)
  write(SAFE/"EXECUTION.json",result);print("RECOVERY3PL_EXECUTION="+json.dumps(result),flush=True)
def compare():
 result=dict(passed=False,original_inventory_before=dict(numerical=10,runtime=48,inferential=101),merged_recovered_cells=0,new_scopes=0,numerical_only=True)
 try:
  ex=read(SAFE/"EXECUTION.json");py=read(D/"Python_INFORMATION.json")
  r=read(SAFE/"R_INFORMATION.json") if(SAFE/"R_INFORMATION.json").exists()else dict(passed=False,error="R information not completed")
  result["reference_error"]=r.get("error")
  gates=dict(execution=ex.get("returncode")==0 and not ex.get("timed_out") and not ex.get("technical_error"),Native=bool(py["preflight"]),R=bool(r.get("passed")))
  if r.get("passed"):
   a=np.asarray(py["covariance"]);b=np.asarray(r["covariance"]);se=np.sqrt(np.diag(b))
   assert a.shape==b.shape==(36,36)
   cg=float(np.max(abs(a-b)/np.outer(se,se)))
   pg=float(np.max(abs(np.asarray(py["probability"])-np.transpose(np.asarray(r["probability"]),(1,0,2)))))
   sg=float(np.max(abs(np.sqrt(np.diag(a))-se)))
   gates.update(SE=bool(np.all(abs(np.sqrt(np.diag(a))-se)<=1e-5+.001*abs(se))),standardized_covariance=cg<=.001,probability=pg<=1e-10,center=max(r["center_gap"],r["center_drift"],np.max(abs(np.asarray(r["center"])-py["center"])))<=1e-12,Jacobian=r["Jacobian_gap"]<=1e-8,score=r["score"]<=1e-5,condition=r["condition"]<=1e8,stability=r["stability"]<=.001,calibration_parameter=r["calibration_parameter_gap"]<=.001,calibration_objective=r["calibration_objective_gap"]<=.001)
   result.update(max_SE_gap=sg,max_standardized_covariance_gap=cg,max_probability_gap=pg)
  result.update(passed=all(gates.values()),gates={k:bool(v)for k,v in gates.items()})
 except Exception as e:result["technical_error"]=repr(e)
 ex=read(SAFE/"EXECUTION.json")
 result["CPU_seconds"]=ex["CPU_seconds"]+cpu()
 result["scientifically_validated_awaiting_production"]=bool(result["passed"])
 result["production_and_main_GREEN_required"]=True
 write(OUT/"COMPARISON.json",result);print("RECOVERY3PL_COMPARISON="+json.dumps(result),flush=True)
if __name__=="__main__":{"run":run,"compare":compare}[sys.argv[1]]()
