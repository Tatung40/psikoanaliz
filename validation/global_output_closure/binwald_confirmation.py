"""BINARY_PARTIAL_WALD_V1 fixed-R confirmation for one profile. ML+MAP per dataset; no R, no retries."""
import hashlib,json,os,resource,signal,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
R=5000;W=4;EST=("ML","MAP")
def scalar(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def save(p,x):
 tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(x,allow_nan=False,default=scalar)+"\n");tmp.replace(p)
def blob(path):
 b=Path(path).read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def root(case):
 d=Path("validation-output/master/binwald_confirmation")/case;d.mkdir(parents=True,exist_ok=True);return d
def blocks(case,J):
 return{"b":np.arange(J)}if case=="1PL_fixed"else{"a":np.array([0]),"b":1+np.arange(J)}if case=="1PL_common"else{"a":np.arange(J),"b":J+np.arange(J)}
def worker(case,k):
 from importlib.metadata import version
 assert version("mirt")=="1.2.0"
 lock=json.loads(Path("validation/global_output_closure/BINWALD_KERNEL_LOCK.json").read_text())
 for f,h in lock["files"].items():assert blob(f)==h,f
 from mirt.results.fit_result import FitResult
 from validation.mega_scientific_closure.univariate_kernel import vector
 from validation.global_output_closure.binwald_information import information
 from validation.global_output_closure.binwald_pilot import generate,fit,spec,PROFILES
 pi=PROFILES.index(case);N,J,vtrue,_,_,mask=spec(case);q,w=np.polynomial.hermite.hermgauss(61);q=q*np.sqrt(2);w=w/np.sqrt(np.pi)
 path=root(case)/("worker%d.jsonl"%k);done=set()
 if path.exists():done={json.loads(l)["replicate"]for l in path.read_text().splitlines()}
 state=dict(completed=len(done))
 def checkpoint(incomplete=True):save(root(case)/("WORKER%d_STATE.json"%k),dict(worker=k,completed=state["completed"],CPU_seconds=time.process_time(),incomplete=incomplete))
 def stop(sig,frame):checkpoint();raise SystemExit(124)
 signal.signal(signal.SIGXCPU,stop);signal.signal(signal.SIGTERM,stop)
 with path.open("a",buffering=1)as log:
  for rep in range(k,R,W):
   if rep in done:continue
   x=generate(case,[20261208,7301,1,pi,rep]);row=dict(replicate=rep,response_sha256=hashlib.sha256(x.tobytes()).hexdigest(),estimators={})
   for est in EST:
    c=dict(refused=True,fit_API_attempted=0);t=time.process_time()
    try:
     if any(set(a[np.isfinite(a)])!={0.,1.}for a in x.T):raise ValueError("Observed categories gate")
     c["fit_API_attempted"]=1;o=fit(case,est,x)
     if not o.fit.converged:raise ValueError("Convergence gate")
     for field,exp in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
      val=getattr(o.fit,field,None)
      if val is not None and not np.array_equal(np.asarray(val),exp):raise ValueError("Latent N01 gate")
     m=FitResult.from_dict(o.fit.to_dict(include_standard_errors=False)).model;v=vector(o.masked_profile,m.parameters)
     if o.fit.n_parameters!=len(v)or len(v)!=len(vtrue):raise ValueError("Free-parameter mask gate")
     z=information(case,est,v,x,q,w)
     if not z["preflight"]or abs(z["common_logLik"]-o.fit.log_likelihood)>1e-6:raise ValueError("Score/PD/condition/Richardson/interior/likelihood gate")
     se=np.asarray(z["SE"]);c.update(refused=False,covered=(abs(v-vtrue)<=1.96*se).astype(int).tolist(),estimate=v,SE=se,KKT=z["score_per_person"],condition=z["condition"],stability=z["information_stability"],identity=z["Louis_Richardson_identity"])
    except Exception as e:c["error"]=type(e).__name__+": "+str(e)[:200]
    c["CPU_seconds"]=time.process_time()-t;row["estimators"][est]=c
   log.write(json.dumps(row,default=scalar,allow_nan=False)+"\n");state["completed"]+=1
   if state["completed"]%100==0:checkpoint()
 checkpoint(False);print("BINWALD_WORKER_DONE="+json.dumps(dict(case=case,worker=k,completed=state["completed"],CPU_seconds=time.process_time())),flush=True)
def run(case,cap):
 def one(k):
  def lim():resource.setrlimit(resource.RLIMIT_CPU,(cap,cap+1))
  with(root(case)/("worker%d.log"%k)).open("w")as f:r=subprocess.run([sys.executable,__file__,"worker",case,str(k)],stdout=f,stderr=subprocess.STDOUT,preexec_fn=lim)
  return dict(worker=k,returncode=r.returncode,CPU_cap=cap)
 b=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.process_time()
 with ThreadPoolExecutor(max_workers=W)as p:rows=list(p.map(one,range(W)))
 a=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=a.ru_utime+a.ru_stime-b.ru_utime-b.ru_stime+time.process_time()-t
 out=dict(case=case,workers=rows,CPU_seconds=cpu,source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"))
 save(root(case)/"EXECUTION.json",out);print("BINWALD_EXECUTION="+json.dumps(out),flush=True)
def evaluate(case):
 from validation.global_output_closure.binwald_pilot import spec
 N,J,vtrue,_,_,_=spec(case);rows={}
 for k in range(W):
  p=root(case)/("worker%d.jsonl"%k)
  if p.exists():
   for l in p.read_text().splitlines():
    r=json.loads(l);assert r["replicate"]not in rows and r["replicate"]%W==k;rows[r["replicate"]]=r
 complete=set(rows)==set(range(R));out={}
 for est in EST:
  recs=[rows[i]["estimators"][est]for i in sorted(rows)];cov=np.asarray([r["covered"]if not r["refused"]else[0]*len(vtrue)for r in recs],float)
  refusal=float(np.mean([r["refused"]for r in recs]))if recs else None;errors={}
  for r in recs:
   if r["refused"]:errors[r.get("error","?")]=errors.get(r.get("error","?"),0)+1
  for name,idx in blocks(case,J).items():
   Z=cov[:,idx].mean(1);mean=float(Z.mean());mcse=float(Z.std(ddof=1)/np.sqrt(len(Z)));lo,hi=mean-2.690*mcse,mean+2.690*mcse
   gates=dict(fixed_R=complete,coverage=.925<=mean<=.975,simultaneous=lo>=.925 and hi<=.975,MCSE=mcse<=.004,refusal=refusal<=.01)
   out["%s|%s|item_%s"%(case,est,name)]=dict(passed=all(gates.values()),gates=gates,datasets=len(recs),coverage_block=mean,MCSE=mcse,simultaneous_interval=[lo,hi],refusal_rate=refusal,refusal_reasons=errors,per_parameter_coverage=cov[:,idx].mean(0).tolist())
 ex=json.loads((root(case)/"EXECUTION.json").read_text())
 res=dict(case=case,complete=complete,R=R,blocks=out,CPU_seconds=ex["CPU_seconds"],source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),new_R=0,historical_promotions=0)
 save(root(case)/"SUMMARY.json",res);print("BINWALD_SUMMARY="+json.dumps(res),flush=True)
if __name__=="__main__":
 a=sys.argv
 if a[1]=="worker":worker(a[2],int(a[3]))
 elif a[1]=="run":run(a[2],int(a[3]))
 elif a[1]=="evaluate":evaluate(a[2])
