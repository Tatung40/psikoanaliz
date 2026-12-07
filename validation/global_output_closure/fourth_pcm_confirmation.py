"""Automatic fixed-R paired PCM confirmation. One calibration per case, no retries/R/scoring."""
import hashlib,json,os,resource,signal,subprocess,sys,time,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import softmax
from validation.global_output_closure.fourth_pcm_information import information
ROOT=Path("validation-output/master/fourth_pcm_confirmation");ROOT.mkdir(parents=True,exist_ok=True)
R=5000;PROFILES=("complete","partial")
def scalar(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def save(p,x):
 tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(x,indent=2,allow_nan=False,default=scalar)+"\n");tmp.replace(p)
def blob(path):
 b=Path(path).read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def worker(k):
 import mirt
 from importlib.metadata import version
 assert version("mirt")=="1.2.0"
 expected=json.loads(Path("validation/global_output_closure/MASTER_FOURTH_PCM_KERNEL_LOCK.json").read_text())["git_blob_sha1"]
 assert blob("validation/global_output_closure/fourth_pcm_information.py")==expected
 path=ROOT/("worker%d.jsonl"%k);existing={}
 if path.exists():
  for line in path.read_text().splitlines():
   row=json.loads(line);assert row["replicate"]not in existing;existing[row["replicate"]]=row
 owned=list(range(k,R,2));assert set(existing)<=set(owned)
 pending_path=ROOT/("PENDING_WORKER%d.json"%k)
 pending=json.loads(pending_path.read_text())if pending_path.exists()else None
 current=[None]
 truth=np.linspace(-1,1,8)[:,None]+np.array([-.8,0,.8]);vtrue=truth.ravel()
 q,w=np.polynomial.hermite.hermgauss(61);q*=np.sqrt(2);w/=np.sqrt(np.pi)
 mask=(np.arange(500)[:,None]+2*np.arange(8)[None,:])%17==0
 completed=len(existing);fitcalls=sum(c.get("fit_API_attempted",0)for r in existing.values()for c in r["profiles"].values())
 if pending and pending["replicate"]not in existing:fitcalls+=sum(c.get("fit_API_attempted",0)for c in pending["profiles"].values())
 def checkpoint(incomplete=True):
  save(ROOT/("WORKER%d_STATE.json"%k),dict(worker=k,completed=completed,expected=len(owned),CPU_seconds=time.process_time(),fit_API_attempts=fitcalls,incomplete=incomplete,kernel_git_blob_sha1=expected))
 def interrupted(sig,frame):
  if current[0]is not None:save(pending_path,current[0])
  checkpoint();raise SystemExit(124)
 signal.signal(signal.SIGXCPU,interrupted);signal.signal(signal.SIGTERM,interrupted)
 t=time.process_time()
 with path.open("a",buffering=1)as log:
  for rep in owned:
   if rep in existing:continue
   rng=np.random.default_rng(np.random.SeedSequence([20261207,4401,1,rep]));theta=rng.normal(size=500)
   p=softmax(theta[:,None,None]*np.arange(4)[None,None,:]-np.pad(np.cumsum(truth,1),((0,0),(1,0)))[None,:,:],2)
   complete=(rng.random((500,8,1))>np.cumsum(p,2)).sum(2).astype(float)
   row=pending if pending and pending["replicate"]==rep else dict(replicate=rep,seed=[20261207,4401,1,rep],profiles={})
   current[0]=row
   for profile in PROFILES:
    if profile in row["profiles"]:continue
    x=complete.copy()
    if profile=="partial":x[mask]=np.nan
    c=dict(fit_API_attempted=0,refused=True,covered=[False]*24,response_sha256=hashlib.sha256(x.tobytes()).hexdigest(),error="unfinished resource/infra execution")
    row["profiles"][profile]=c;save(pending_path,row)
    start=time.process_time()
    try:
     if any(set(a[np.isfinite(a)])!=set(range(4))for a in x.T):raise ValueError("Observed categories gate")
     c["fit_API_attempted"]=1;fitcalls+=1;save(pending_path,row)
     fit=mirt.fit_mirt(x,model="PCM",n_categories=4,max_iter=1000,tol=1e-8,n_quadpts=61,priors=None,compute_standard_errors=False,se_method="oakes")
     c.update(converged=bool(fit.converged),iterations=int(fit.n_iterations),logLik=float(fit.log_likelihood))
     if not fit.converged or fit.n_parameters!=24:raise ValueError("Convergence/full24 mask gate")
     m=fit.model
     if not np.array_equal(m.parameters["discrimination"],np.ones(8))or np.asarray(m.free_parameter_masks["discrimination"]).any()or not np.asarray(m.free_parameter_masks["steps"]).all():raise ValueError("Fixed slope/free-step mask gate")
     v=np.asarray(m.parameters["steps"],float).ravel()
     if len(v)!=24 or not np.isfinite(v).all()or np.max(abs(v))>=5.9999:raise ValueError("Physical interior step gate")
     z=information(v,x,q,w)
     if not z["preflight"]or abs(z["common_logLik"]-fit.log_likelihood)>1e-6:raise ValueError("Score/PD/condition/Richardson/likelihood gate")
     se=np.asarray(z["SE"]);covered=abs(v-vtrue)<=1.96*se
     c.pop("error",None)
     c.update(refused=False,covered=covered,estimate=v,SE=se,covariance=z["covariance"],KKT=z["score_per_person"],condition=z["condition"],stability=z["information_stability"],Louis_Richardson_identity=z["Louis_Richardson_identity"])
    except Exception as e:c["error"]=type(e).__name__+": "+str(e)[:300]
    c["CPU_seconds"]=time.process_time()-start;row["profiles"][profile]=c;save(pending_path,row)
   log.write(json.dumps(row,default=scalar,allow_nan=False)+"\n");log.flush()
   completed+=1;current[0]=None
   if completed%50==0:checkpoint()
   if completed%500==0:print("PCM_CHECKPOINT worker=%d completed=%d CPU=%.3f"%(k,completed,time.process_time()),flush=True)
 checkpoint(incomplete=completed!=len(owned))
 print("PCM_WORKER_DONE="+json.dumps(dict(worker=k,completed=completed,CPU_seconds=time.process_time(),fit_API_attempts=fitcalls)),flush=True)
def run_one(k):
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(2500,2501))
 result=dict(worker=k,CPU_limit=2500)
 try:
  with(ROOT/("worker%d.log"%k)).open("w")as f:r=subprocess.run([sys.executable,__file__,"worker",str(k)],stdout=f,stderr=subprocess.STDOUT,preexec_fn=cap,timeout=3500)
  result["returncode"]=r.returncode
 except subprocess.TimeoutExpired:result["timeout"]=True
 return result
def run():
 before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.process_time()
 with ThreadPoolExecutor(max_workers=2)as pool:rows=list(pool.map(run_one,(0,1)))
 after=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+time.process_time()-t
 result=dict(schema=1,source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),workers=rows,CPU_seconds=cpu,new_R=0,confirmation_R=R,raw_before_evaluation=True)
 save(ROOT/"CAMPAIGN_EXECUTION.json",result);print("FOURTH_PCM_CONFIRMATION_EXECUTION="+json.dumps(result),flush=True)
def evaluate():
 started=time.process_time();rows={}
 for k in(0,1):
  path=ROOT/("worker%d.jsonl"%k)
  if path.exists():
   for line in path.read_text().splitlines():
    r=json.loads(line);i=r["replicate"];assert i not in rows and i%2==k;rows[i]=r
 complete=set(rows)==set(range(R));profiles={}
 for profile in PROFILES:
  recs=[rows[i]["profiles"][profile]for i in sorted(rows)]
  coverage=np.asarray([r["covered"]for r in recs],float)if recs else np.empty((0,24))
  Z=coverage.mean(1);mean=float(Z.mean())if len(Z)else None
  mcse=float(Z.std(ddof=1)/np.sqrt(len(Z)))if len(Z)>1 else None
  refusal=float(np.mean([r["refused"]for r in recs]))if recs else None
  lower=mean-2.690*mcse if mcse is not None else None;upper=mean+2.690*mcse if mcse is not None else None
  gates=dict(fixed_R=complete,coverage=bool(mean is not None and .925<=mean<=.975),simultaneous=bool(lower is not None and lower>=.925 and upper<=.975),MCSE=bool(mcse is not None and mcse<=.004),refusal=bool(refusal is not None and refusal<=.01))
  errors={}
  for r in recs:
   if r["refused"]:errors[r.get("error","unknown")]=errors.get(r.get("error","unknown"),0)+1
  profiles[profile]=dict(passed=all(gates.values()),gates=gates,dataset_clusters=len(recs),parameter_denominator=24*len(recs),coverage_block=mean,MCSE=mcse,simultaneous_interval=[lower,upper],refusal_rate=refusal,refusal_reasons=errors,per_parameter_coverage=coverage.mean(0).tolist()if len(recs)else[],fit_API_attempts=sum(r.get("fit_API_attempted",0)for r in recs),scope="Registered PCM N500/J8/C4/ML/GH61 truth and complete or fixed ignorable mask; block-mean point-interval coverage, no universal/itemwise simultaneous or MAR/MNAR claim")
 execution=json.loads((ROOT/"CAMPAIGN_EXECUTION.json").read_text())
 out=dict(schema=1,source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),fixed_R=R,complete=complete,profiles=profiles,CPU_seconds=execution["CPU_seconds"]+time.process_time()-started,new_R=0,confirmation_MC_datasets=len(rows),new_Native_fit_API_attempts=sum(p["fit_API_attempts"]for p in profiles.values()),new_historical_promotions=0,production_integration_pending=True,all_profiles_passed=all(p["passed"]for p in profiles.values()))
 save(ROOT/"CONFIRMATION_SUMMARY.json",out);print("FOURTH_PCM_CONFIRMATION_SUMMARY="+json.dumps(out),flush=True)
 if not complete:raise SystemExit(2)
if __name__=="__main__":
 if sys.argv[1]=="worker":worker(int(sys.argv[2]))
 elif sys.argv[1]=="run":run()
 elif sys.argv[1]=="evaluate":evaluate()
