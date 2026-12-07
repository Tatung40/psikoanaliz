"""Pilot only: new public synthetic PCM pair; no confirmation, scoring or private upload."""
import json,os,resource,subprocess,sys,time,traceback,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.special import softmax
ROOT=Path("validation-output/master/fourth_pcm_pilot");ROOT.mkdir(parents=True,exist_ok=True)
def scalar(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def save(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=scalar)+"\n")
def native(profile):
 d=ROOT/profile;d.mkdir(exist_ok=True)
 result=dict(passed=False,new_Native_calibrations=0,profile=profile)
 try:
  import mirt
  from mirt.results.fit_result import FitResult
  from validation.global_output_closure.fourth_pcm_information import information
  from validation.mega_scientific_closure.univariate_kernel import information as numerical,vector
  from importlib.metadata import version
  assert version("mirt")=="1.2.0"
  cfg=dict(case="PCM",model="PCM",fixed=False,common=False,estimation="ML",N=500,J=8,n_categories=4,prior=None)
  rng=np.random.default_rng(np.random.SeedSequence([20261207,4401,0,0]))
  truth=np.linspace(-1,1,8)[:,None]+np.array([-.8,0,.8]);theta=rng.normal(size=500)
  prob=softmax(theta[:,None,None]*np.arange(4)[None,None,:]-np.pad(np.cumsum(truth,1),((0,0),(1,0)))[None,:,:],2)
  x=(rng.random((500,8,1))>np.cumsum(prob,2)).sum(2).astype(float)
  if profile=="partial":x[(np.arange(500)[:,None]+2*np.arange(8)[None,:])%17==0]=np.nan
  # Persist raw generated public responses locally before fitting; upload whitelist excludes this file.
  pd.DataFrame(x,columns=["M%03d"%(j+1)for j in range(8)]).to_csv(d/"data.csv",index=False)
  save(d/"CONFIG.json",cfg)
  q,w=np.polynomial.hermite.hermgauss(61);q*=np.sqrt(2);w/=np.sqrt(np.pi)
  pd.DataFrame(dict(theta=q,weight=w)).to_csv(d/"integration.csv",index=False)
  save(d/"CLAIM.json",dict(profile=profile,seed=[20261207,4401,0,0],response_sha256=hashlib.sha256(x.tobytes()).hexdigest(),truth=truth,new_fit=1))
  result["new_Native_calibrations"]=1;t=time.process_time()
  fit=mirt.fit_mirt(x,model="PCM",n_categories=4,max_iter=1000,tol=1e-8,n_quadpts=61,priors=None,compute_standard_errors=False,se_method="oakes")
  result.update(converged=bool(fit.converged),iterations=int(fit.n_iterations),fit_CPU=time.process_time()-t)
  save(d/"NATIVE_ITEM_POINT.json",dict(parameters={k:np.asarray(v)for k,v in fit.model.parameters.items()},converged=fit.converged,logLik=fit.log_likelihood,n_parameters=fit.n_parameters,iterations=fit.n_iterations))
  assert fit.converged and fit.n_parameters==24
  model=FitResult.from_dict(fit.to_dict(include_standard_errors=False)).model
  assert np.array_equal(model.parameters["discrimination"],np.ones(8))
  assert not np.asarray(model.free_parameter_masks["discrimination"]).any()and np.asarray(model.free_parameter_masks["steps"]).all()
  v=vector(cfg,model.parameters);assert len(v)==24 and np.max(abs(v))<5.9999
  t=time.process_time();a=information(v,x,q,w);result["analytic_full_information_CPU"]=time.process_time()-t
  save(d/"Python_INFORMATION.json",a);assert a["preflight"]
  assert abs(a["common_logLik"]-fit.log_likelihood)<=1e-6
  t=time.process_time();old=numerical(cfg,model,x,q,w,v);result["unchanged_numerical_reference_CPU"]=time.process_time()-t
  save(d/"NUMERICAL_INFORMATION.json",old);assert old["preflight"]
  C=np.asarray(a["covariance"]);V=np.asarray(old["covariance"]);s=np.sqrt(np.diag(V))
  gap=np.max(abs(C-V)/np.outer(s,s));se_gap=np.max(abs(np.sqrt(np.diag(C))-s))
  gates=dict(Louis_native_cov=bool(gap<=.001),Louis_native_SE=bool(np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*abs(s))),probability=bool(np.max(abs(np.asarray(a["probability"])-old["probability"]))<=1e-10),center=bool(np.array_equal(a["center"],v)))
  result.update(gates=gates,max_stdcov=float(gap),max_SE=float(se_gap),analytic_pipeline_CPU=result["fit_CPU"]+result["analytic_full_information_CPU"])
  assert all(gates.values());result["passed"]=True
 except Exception:result["error"]=traceback.format_exc()
 result["process_CPU_seconds"]=time.process_time();save(d/"NATIVE_EXECUTION.json",result);print("FOURTH_PCM_NATIVE="+json.dumps(result,default=scalar),flush=True)
def command(args,cap,log):
 def limit():resource.setrlimit(resource.RLIMIT_CPU,(cap,cap+1))
 out=dict(CPU_cap=cap,command=args)
 try:
  with log.open("w")as f:r=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,preexec_fn=limit,timeout=cap+90)
  out["returncode"]=r.returncode
 except subprocess.TimeoutExpired:out["timeout"]=True
 return out
def run_profile(profile):
 d=ROOT/profile;d.mkdir(exist_ok=True)
 n=command([sys.executable,__file__,"native",profile],40,d/"Native.log")
 result=dict(profile=profile,Native_process=n,R_attempted=False)
 f=d/"NATIVE_EXECUTION.json"
 if n.get("returncode")==0 and f.exists()and json.loads(f.read_text())["passed"]:
  result["R_attempted"]=True
  result["R_process"]=command(["Rscript","validation/mega_scientific_closure/univariate_reference.R",str(d)],75,d/"R.log")
 save(d/"EXECUTION.json",result);return result
def run():
 before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.process_time()
 with ThreadPoolExecutor(max_workers=2)as pool:rs=list(pool.map(run_profile,("complete","partial")))
 after=resource.getrusage(resource.RUSAGE_CHILDREN)
 cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+time.process_time()-t
 save(ROOT/"PILOT_EXECUTION.json",dict(records=rs,CPU_seconds=cpu,CPU_reservation=240,development_simulation_datasets=1,confirmation_MC_datasets=0,confirmation_executed=False))
 print("FOURTH_PCM_PILOT_EXECUTION="+json.dumps(dict(CPU_seconds=cpu,records=rs)),flush=True)
def compare():
 started=time.process_time();records={}
 for profile in("complete","partial"):
  d=ROOT/profile;z=dict(passed=False)
  try:
   n=json.loads((d/"NATIVE_EXECUTION.json").read_text());a=json.loads((d/"Python_INFORMATION.json").read_text());r=json.loads((d/"R_INFORMATION.json").read_text())
   assert n["passed"]and r["passed"]
   C=np.asarray(a["covariance"]);V=np.asarray(r["covariance"]);s=np.sqrt(np.diag(V));diff=abs(np.sqrt(np.diag(C))-s)
   std=float(np.max(abs(C-V)/np.outer(s,s)));pg=float(np.max(abs(np.asarray(a["probability"])-np.transpose(r["probability"],(1,0,2)))))
   gates=dict(SE=bool(np.all(diff<=1e-5+.001*abs(s))),stdcov=std<=.001,probability=pg<=1e-10,center=bool(max(r["center_gap"],r["center_drift"],np.max(abs(np.asarray(r["center"])-a["center"])))<=1e-12),Jacobian=r["Jacobian_gap"]<=1e-8,score=max(r["score"],a["score_per_person"])<=1e-5,condition=max(r["condition"],a["condition"])<=1e8,stability=max(r["stability"],a["information_stability"])<=.001)
   z.update(passed=all(gates.values()),gates=gates,max_SE=float(diff.max()),max_stdcov=std,max_probability=pg,analytic_pipeline_CPU=n["analytic_pipeline_CPU"],condition=a["condition"],score=a["score_per_person"])
  except Exception as e:z["error"]=str(e)
  records[profile]=z
 execution=json.loads((ROOT/"PILOT_EXECUTION.json").read_text())
 cpu=execution["CPU_seconds"]+time.process_time()-started
 out=dict(schema=1,source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),profiles=records,CPU_seconds=cpu,development_simulation_datasets=1,confirmation_MC_datasets=0,new_inferential_cells=0,confirmation_executed=False,new_Native_calibrations=sum(json.loads((ROOT/p/"NATIVE_EXECUTION.json").read_text()).get("new_Native_calibrations",0)for p in("complete","partial")if(ROOT/p/"NATIVE_EXECUTION.json").exists()),new_R_reference_attempts=sum(json.loads((ROOT/p/"EXECUTION.json").read_text()).get("R_attempted",False)for p in("complete","partial")),completed_R_calibrations=sum((ROOT/p/"R_OPTIM_RAW.json").exists()for p in("complete","partial")))
 for p,z in records.items():
  if z.get("passed"):z["confirmation_CPU_prediction_5000"]=1.5*z["analytic_pipeline_CPU"]*5000+120
 out["passed"]=all(z["passed"]for z in records.values());save(ROOT/"COMPARISON.json",out)
 print("FOURTH_PCM_PILOT_COMPARISON="+json.dumps(out,default=scalar),flush=True)
 if not out["passed"]:raise SystemExit(1)
if __name__=="__main__":
 if sys.argv[1]=="native":native(sys.argv[2])
 elif sys.argv[1]=="run":run()
 elif sys.argv[1]=="compare":compare()
