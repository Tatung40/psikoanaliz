"""Cache-free verification of the archived actual nleqslv Newton point (run 48068829760); no R root call, no refit."""
import hashlib,json,os,resource,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path("validation-output/map3pl_cachefree");D=ROOT/"work";SAFE=ROOT/"item_raw"
def read(p):return json.loads(p.read_text())
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
def cpu():
 r=resource.getrusage(resource.RUSAGE_CHILDREN);return time.process_time()+r.ru_utime+r.ru_stime
def run():
 D.mkdir(parents=True,exist_ok=True);SAFE.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
 ex=dict(new_Native_fits=0,new_MC=0,new_R_process_attempts=0,new_R_optimizer_attempts=0,reservation_CPU_seconds=60,source=os.getenv("GITHUB_SHA"),run=os.getenv("GITHUB_RUN_ID"))
 try:
  matches=list((ROOT/"archive").rglob("partial_3PL_MAP/CONFIG.json"));assert len(matches)==1
  src=matches[0].parent;ml=src.parent/"partial_3PL_ML";hashes={}
  # Identical response realization and mask justify reusing the completed cold observed-score audit.
  assert hashlib.sha256((src/"data.csv").read_bytes()).hexdigest()==hashlib.sha256((ml/"data.csv").read_bytes()).hexdigest()
  for n in("CONFIG.json","data.csv","integration.csv","Python_INFORMATION.json","NATIVE_FIT.json","NATIVE_EXECUTION.json","R_JACOBIAN.json"):
   raw=(src/n).read_bytes();hashes[n]=hashlib.sha256(raw).hexdigest();(D/n).write_bytes(raw)
  for n in("R_INFORMATION.json","R_OPTIM_RAW.json"):
   if(src/n).exists():shutil.copyfile(src/n,SAFE/("PRIOR_"+n))
  cfg=read(D/"CONFIG.json");py=read(D/"Python_INFORMATION.json");native=read(D/"NATIVE_EXECUTION.json")
  assert cfg["case"]=="3PL"and cfg["estimation"]=="MAP"and cfg["N"]==3000 and cfg["J"]==12 and cfg["design"]=="partial"
  assert cfg["settings"]==dict(max_iter=1000,tol=1e-8,n_quadpts=61)
  assert cfg["prior"]=="a~LogNormal(0,.5),b~N(0,2),c~Beta(2,8), native physical coordinates"
  assert native["calibration_completed"]and native["converged"]and py["preflight"]and py["score_per_person"]<=1e-5 and py["condition"]<=1e8 and py["information_stability"]<=.001
  v=np.asarray(py["center"]);assert v.shape==(36,)and np.all((v[:12]>.1001)&(v[:12]<4.9999))and np.max(abs(v[12:24]))<5.9999 and np.all((v[24:]>.0001)&(v[24:]<.4999))
  write(SAFE/"SOURCE_MANIFEST.json",dict(archive_run=47541868939,artifact=15942002564,files=hashes,same_response_realization_as_completed_ML_cold_gradient_audit=True,new_Native_fits=0,physical_prior_unchanged=True))
  prev=ROOT/"previous";manifest=read(prev/"SOURCE_MANIFEST.json")
  assert manifest["files"]==hashes,"Saved independent calibration source mismatch"
  for n in("R_OPTIM_RAW.json","R_CALIBRATION_DIAGNOSTICS.json","R_INFORMATION.json"):
   shutil.copyfile(prev/n,D/("PREVIOUS_"+n));shutil.copyfile(prev/n,SAFE/("PREVIOUS_"+n))
  shutil.copyfile(prev/"MAP_GRADIENT_AUDIT.json",D/"MAP_GRADIENT_AUDIT.json")
  rr=ROOT/"rootraw";rman=read(rr/"SOURCE_MANIFEST.json");assert rman["files"]==hashes,"Archived root source mismatch"
  rex=read(rr/"EXECUTION.json");assert rex["run"]=="48068829760"and rex["new_R_root_continuation_attempts"]==1 and rex["returned_R_root_results"]==1
  for n in("R_ROOT_RAW.json","R_ROOT_PREPARATION.json"):
   shutil.copyfile(rr/n,D/("ARCHIVED_"+n));shutil.copyfile(rr/n,SAFE/("ARCHIVED_"+n))
  ex["reused_archived_root_run"]=48068829760;ex["new_R_root_continuation_attempts"]=0
  ex["new_cold_R_calibrations"]=0;ex["reused_independent_cold_run"]=48065292654
  def cap():resource.setrlimit(resource.RLIMIT_CPU,(60,61))
  ex["new_R_process_attempts"]=1
  with(D/"R_stdout.log").open("w")as log:p=subprocess.run(["Rscript","validation/global_output_closure/map3pl_cachefree_reference.R",str(D)],stdout=log,stderr=subprocess.STDOUT,timeout=120,preexec_fn=cap)
  ex["returncode"]=p.returncode
 except subprocess.TimeoutExpired:ex["timed_out"]=True
 except Exception as e:ex["technical_error"]=repr(e)
 finally:
  allowed=("R_VERSIONS.json","R_JACOBIAN.json","MAP_GRADIENT_AUDIT.json","R_OPTIM_STARTED.json","R_OPTIM_RAW.json","R_CALIBRATION_DIAGNOSTICS.json","R_INFORMATION_API.json","R_RAW_HESSIANS.json","R_RAW_COVARIANCE.json","R_INFORMATION.json","R_CACHEFREE_ROOT.json")
  for n in allowed:
   if(D/n).exists():shutil.copyfile(D/n,SAFE/n)
  ex["new_R_optimizer_attempts"]=0;ex["new_R_root_continuation_attempts"]=0;ex["new_cold_R_calibrations"]=0;ex["cachefree_root_verified"]=int((D/"R_CACHEFREE_ROOT.json").exists())
  ex.update(CPU_seconds=cpu(),wall_seconds=time.perf_counter()-start);write(SAFE/"EXECUTION.json",ex);print("MAP3PL_CACHEFREE_EXECUTION="+json.dumps(ex),flush=True)
def compare():
 ex=read(SAFE/"EXECUTION.json");out=dict(passed=False,numerical_only=True,uncertainty_estimand="Posterior curvature SD at physical MAP mode, NOT sampling SE/coverage",new_scopes=0,merged_cells=0)
 try:
  py=read(D/"Python_INFORMATION.json");r=read(SAFE/"R_INFORMATION.json")if(SAFE/"R_INFORMATION.json").exists()else dict(passed=False,error="R information incomplete")
  gates=dict(execution=ex.get("returncode")==0 and not ex.get("technical_error")and not ex.get("timed_out"),Native=bool(py["preflight"]),R=bool(r.get("passed")))
  out["reference_error"]=r.get("error")
  if r.get("passed"):
   A=np.asarray(py["covariance"]);B=np.asarray(r["covariance"]);rs=np.sqrt(np.diag(B));assert A.shape==B.shape==(36,36)
   cg=float(np.max(abs(A-B)/np.outer(rs,rs)));pg=float(np.max(abs(np.asarray(py["probability"])-np.transpose(np.asarray(r["probability"]),(1,0,2)))))
   gates.update(SE=bool(np.all(abs(np.sqrt(np.diag(A))-rs)<=1e-5+.001*abs(rs))),standardized_covariance=cg<=.001,probability=pg<=1e-10,center=max(r["center_gap"],r["center_drift"],np.max(abs(np.asarray(r["center"])-py["center"])))<=1e-12,Jacobian=r["Jacobian_gap"]<=1e-8,score=r["score"]<=1e-5,condition=r["condition"]<=1e8,stability=r["stability"]<=.001,calibration_parameter=r["calibration_parameter_gap"]<=.001,calibration_objective=r["calibration_objective_gap"]<=.001)
   out.update(max_SE_gap=float(np.max(abs(np.sqrt(np.diag(A))-rs))),max_standardized_covariance_gap=cg,max_probability_gap=pg)
  out.update(passed=all(gates.values()),gates={k:bool(v)for k,v in gates.items()})
 except Exception as e:out["technical_error"]=repr(e)
 if(SAFE/"PREVIOUS_R_CALIBRATION_DIAGNOSTICS.json").exists():
  q=read(SAFE/"PREVIOUS_R_CALIBRATION_DIAGNOSTICS.json");out["previous_R_diagnostics"]={k:q[k]for k in("score_at_R","score_at_native","parameter_gap","objective_gap")}
 if(SAFE/"ARCHIVED_R_ROOT_RAW.json").exists():
  q=read(SAFE/"ARCHIVED_R_ROOT_RAW.json");out["archived_root_result_cache_affected"]={k:q[k]for k in("termcd","iterations","score_before","score_after","max_delta","objective_gain")}
 if(SAFE/"R_CACHEFREE_ROOT.json").exists():
  q=read(SAFE/"R_CACHEFREE_ROOT.json");out["cachefree_root"]={k:q[k]for k in("integrity_vs_w0_plus_predicted_delta","cachefree_score_before","cachefree_score_after","max_delta","objective_gain","documented_termcd1_criterion_met")}
 out["CPU_seconds"]=ex["CPU_seconds"]+cpu();out["scientifically_validated_awaiting_production"]=out["passed"]
 write(ROOT/"COMPARISON.json",out);print("MAP3PL_CACHEFREE_COMPARISON="+json.dumps(out),flush=True)
if __name__=="__main__":{"run":run,"compare":compare}[sys.argv[1]]()
