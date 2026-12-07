"""Fixed prospective frequency study. No item fits, R, scoring or per-replication agents."""
import json,os,sys,time,resource,subprocess,signal
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import beta
from core.equating_ctt import single_group,equate_groups
from core.equating_shared_uncertainty import bootstrap_frequency_see
ROOT=Path("validation-output/master/frequency_confirmation");ROOT.mkdir(parents=True,exist_ok=True)
R=32000;NS=(300,1000);MODELS=("SG_linear","SG_equipercentile","EG_equipercentile")
def scalar(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def save(p,d):
 q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(d,indent=2,allow_nan=False,default=scalar)+"\n");q.replace(p)
def worker(k):
 raw=json.loads(Path("validation-output/master/frequency_pilot/RAW_REFERENCE.json").read_text())
 assert raw["versions"]["equate"]=="2.0.9"
 P=np.asarray(raw["population"]["P"],float);fx=np.asarray(raw["population"]["fx"],float);fy=np.asarray(raw["population"]["fy"],float)
 assert np.array_equal(P,2+(3*np.arange(8)[:,None]+5*np.arange(8)[None,:]+np.arange(8)[:,None]*np.arange(8)[None,:])%7)
 assert np.array_equal(fx,2+(3*np.arange(8)+1)%7)and np.array_equal(fy,3+(5*np.arange(8)+2)%9)
 P/=P.sum();fx/=fx.sum();fy/=fy.sum()
 assert max(P.sum(0).max(),P.sum(1).max(),fx.max(),fy.max())<=.25
 path=ROOT/("worker%d.jsonl"%k);existing={}
 if path.exists():
  for l in path.read_text().splitlines():
   row=json.loads(l);assert row["index"]not in existing;existing[row["index"]]=row
 pendingpath=ROOT/("PENDING_WORKER%d.json"%k);pending=json.loads(pendingpath.read_text())if pendingpath.exists()else None
 owned=list(range(k,2*R,2));assert set(existing)<=set(owned);completed=len(existing);current=[None]
 def checkpoint(incomplete=True):save(ROOT/("WORKER%d_STATE.json"%k),dict(worker=k,completed=completed,expected=len(owned),CPU_seconds=time.process_time(),incomplete=incomplete))
 def interrupted(sig,frame):
  if current[0]is not None:save(pendingpath,current[0])
  checkpoint();raise SystemExit(124)
 signal.signal(signal.SIGXCPU,interrupted);signal.signal(signal.SIGTERM,interrupted)
 with path.open("a",buffering=1)as log:
  for index in owned:
   if index in existing:continue
   N=NS[index//R];rep=index%R;rng=np.random.default_rng(np.random.SeedSequence([20261207,5501,1,N,rep]))
   S=rng.multinomial(N,P.ravel()).reshape(8,8);F=rng.multinomial(N,fx);G=rng.multinomial(N,fy)
   row=pending if pending and pending["index"]==index else dict(index=index,N=N,replicate=rep,SG=S,fx=F,fy=G,profiles={})
   current[0]=row;common=None
   for name in MODELS:
    design,kind=name.split("_",1);truth=np.asarray(raw["profiles"][name]["truth"],float)
    seed=np.random.SeedSequence([20261207,5502,1,N,rep,0 if design=="SG"else 1])
    if name in row["profiles"]:
     if name=="SG_linear":
      sampler=np.random.default_rng(seed);common=[dict(x=sampler.multinomial(N,(S/S.sum()).ravel()).reshape(S.shape).tolist())for _ in range(64)]
     continue
    q=dict(refused=True,point=None,SEE=None,covered=[False]*8,error="unfinishedresourceexecution")
    row["profiles"][name]=q;save(pendingpath,row)
    try:
     point=np.asarray(single_group(S,type=kind)["yx"]if design=="SG"else equate_groups(F,G,type=kind)["yx"],float)
     if point.shape!=(8,)or not np.isfinite(point).all():raise ValueError("Nonfinite point; bias gate must fail")
     q["point"]=point.tolist()
     args=dict(xy=S,draws=common)if design=="SG"else dict(fx=F,fy=G)
     z=bootstrap_frequency_see(design,kind,seed=seed,**args)
     if name=="SG_linear":common=z["draws"]
     se=np.asarray(z["SEE"],float)
     if se.shape!=(8,)or not np.isfinite(se).all()or np.any(se<=0):raise ValueError("Nonpositive/nonfinite SEE")
     q.update(refused=False,SEE=se,covered=abs(point-truth)<=1.959963984540054*se);q.pop("error",None)
    except Exception as e:q["error"]=type(e).__name__+": "+str(e)[:250]
    row["profiles"][name]=q;save(pendingpath,row)
   log.write(json.dumps(row,allow_nan=False,default=scalar)+"\n");log.flush();completed+=1;current[0]=None
   if completed%50==0:checkpoint()
   if completed%4000==0:print("FREQUENCY_CHECKPOINT worker=%d completed=%d CPU=%.2f"%(k,completed,time.process_time()),flush=True)
 checkpoint(incomplete=completed!=len(owned))
def run_one(k):
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(950,951))
 out=dict(worker=k,CPU_limit=950)
 try:
  with(ROOT/("worker%d.log"%k)).open("w")as f:r=subprocess.run([sys.executable,__file__,"worker",str(k)],stdout=f,stderr=subprocess.STDOUT,preexec_fn=cap,timeout=1800)
  out["returncode"]=r.returncode
 except subprocess.TimeoutExpired:out["timeout"]=True
 return out
def run():
 before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.process_time()
 with ThreadPoolExecutor(max_workers=2)as pool:rows=list(pool.map(run_one,(0,1)))
 after=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+time.process_time()-t
 out=dict(source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),workers=rows,CPU_seconds=cpu,new_R=0,new_item_calibrations=0,raw_before_evaluation=True)
 save(ROOT/"EXECUTION.json",out);print("FREQUENCY_CONFIRMATION_EXECUTION="+json.dumps(out))
def evaluate():
 started=time.process_time();raw=json.loads(Path("validation-output/master/frequency_pilot/RAW_REFERENCE.json").read_text());rows={}
 for k in(0,1):
  p=ROOT/("worker%d.jsonl"%k)
  if p.exists():
   for line in p.read_text().splitlines():
    row=json.loads(line);assert row["index"]not in rows;rows[row["index"]]=row
 complete=set(rows)==set(range(2*R));models={}
 for N in NS:
  selected=[rows[i]for i in sorted(rows)if rows[i]["N"]==N]
  for name in MODELS:
   recs=[r["profiles"][name]for r in selected];truth=np.asarray(raw["profiles"][name]["truth"])
   covered=np.asarray([r["covered"]for r in recs],float).reshape(-1,8);failed=np.asarray([r["refused"]for r in recs],bool);n=len(recs)
   points=np.asarray([r["point"]if r["point"]is not None else[float("nan")]*8 for r in recs],float).reshape(-1,8)
   endpoints=[]
   for j in range(8):
    c=int(covered[:,j].sum());coverage=c/n if n else None;worst=(c+int(failed.sum()))/n if n else None
    mcse=float(covered[:,j].std(ddof=1)/np.sqrt(n))if n>1 else None
    valid=bool(n and np.isfinite(points[:,j]).all());err=points[:,j]-truth[j]if valid else None
    bias=float(err.mean())if valid else None;bs=float(err.std(ddof=1)/np.sqrt(n))if valid and n>1 else None
    tail=.05/(2*48)
    interval=[float(beta.ppf(tail,c,n-c+1))if c else 0.,float(beta.ppf(1-tail,c+1,n-c))if c<n else 1.]if n else None
    gates=dict(fixed_R=n==R,coverage=bool(coverage is not None and .93<=coverage<=.97 and .93<=worst<=.97),MCSE=bool(mcse is not None and mcse<=.004),bias=bool(bs is not None and abs(bias)+2.576*bs<=.05),refusal=bool(n and failed.mean()<=.01))
    moments=None
    if valid:
     centered=err-err.mean();moments=dict(variance=float(np.mean(centered**2)),fourth=float(np.mean(centered**4)),sixth=float(np.mean(centered**6)),planning_alternative_supported_descriptively=bool(abs(bias)<=.005 and np.mean(centered**2)<=1 and np.mean(centered**4)<=10 and np.mean(centered**6)<=100))
    endpoints.append(dict(score=j,passed=all(gates.values()),gates=gates,coverage=coverage,worst_case_coverage=worst,MCSE=mcse,bias=bias,MCSE_bias=bs,simultaneous_MC_CP95=interval,moment_diagnostics=moments))
   models[name+"_N"+str(N)]=dict(passed=bool(complete and all(e["passed"]for e in endpoints)),dataset_clusters=n,refusals=int(failed.sum()),endpoints=endpoints,scope="Registered8scorepopulation/N/fixed64bootstrap algorithm, pointwiseintervals only; no generic/NEAT/kernel claim")
 execution=json.loads((ROOT/"EXECUTION.json").read_text())
 out=dict(source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),complete=complete,R_per_N=R,independent_study_clusters=len(rows),profiles=models,CPU_seconds=execution["CPU_seconds"]+time.process_time()-started,new_R=0,new_item_calibrations=0,all_profiles_passed=all(x["passed"]for x in models.values()),no_historical_promotion_without_scope_and_production=True)
 save(ROOT/"SUMMARY.json",out);print("FREQUENCY_CONFIRMATION_SUMMARY="+json.dumps(out))
 if not complete:raise SystemExit(2)
if __name__=="__main__":
 if sys.argv[1]=="worker":worker(int(sys.argv[2]))
 elif sys.argv[1]=="run":run()
 elif sys.argv[1]=="evaluate":evaluate()
