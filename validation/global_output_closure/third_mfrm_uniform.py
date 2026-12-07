import json,os,resource,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
from core import mfrm as M
from validation.global_output_closure.third_mfrm_uniform_kernel import contrast,evaluate,fit,information
OUT=Path("validation-output/master/third_mfrm_uniform")/os.environ.get("MFRM_PROFILE","complete");OUT.mkdir(parents=True,exist_ok=True)
def save(n,v): (OUT/n).write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.tolist()if hasattr(x,"tolist")else bool(x))+"\n")
def native():
 start=time.process_time();rec=dict(passed=False,new_native_calibrations=0,fit_started=False)
 try:
  old=json.loads(Path("validation/global_output_closure/MASTER_MFRM_ARCHIVED_EVIDENCE.json").read_text())["proof"]["POINT.json"]
  raw=pd.read_csv("examples/mfrm/four_facet.csv");d,report=M.prepare(raw,"person_id","item_id","rater_id","score",extra=("task_id",))
  fields=["item","rater","facet1"];levels=old["levels"];contexts=d[fields].drop_duplicates().sort_values(fields).reset_index(drop=True)
  X=np.column_stack([contrast(len(levels[f]))[[levels[f].index(v)for v in contexts[f]]]for f in fields])
  keys=lambda frame:frame.astype(str).agg("|".join,axis=1);lookup={v:i for i,v in enumerate(keys(contexts))}
  x=d.assign(context=keys(d[fields]).map(lookup)).pivot(index="person",columns="context",values="score").reindex(columns=range(24)).to_numpy(float,copy=True)
  assert x.shape==(250,24)and np.isfinite(x).all()and np.linalg.matrix_rank(np.c_[np.ones(24),X])==7
  if os.environ.get("MFRM_PROFILE")=="missing":
   x[(np.arange(250)[:,None]+2*np.arange(24)[None,:])%5==0]=np.nan
  pd.DataFrame(x).to_csv(OUT/"data.csv",header=False,index=False);np.savetxt(OUT/"design.csv",X,delimiter=",")
  v=np.array(json.loads(Path("validation-output/third_uniform_complete/NATIVE_RAW.json").read_text())["center"])if os.environ.get("MFRM_PROFILE")=="missing"else np.array(old["point"]);value,grad=evaluate(v,x,X,gradient=True)
  checks=[]
  for j in range(len(v)):
   h=1e-5*max(1,abs(v[j]));e=np.eye(len(v))[j]*h;checks.append(abs(grad[j]-(evaluate(v+e,x,X)-evaluate(v-e,x,X))/(2*h)))
  save("NATIVE_GRADIENT_CHECK.json",dict(max_gap=max(checks),passed=max(checks)<=1e-5))
  assert max(checks)<=1e-5,"Native analytic score check failed"
  rec.update(new_native_calibrations=1,fit_started=True)
  rec.update(fit(x,X,v));save("NATIVE_CALIBRATION_RAW.json",rec)
  assert rec["converged"],"Native optimizer gate failed"
  point=np.array(rec["center"]);assert np.exp(point[-1])>.0011
  assert rec["logLik"]>=rec["initial_logLik"]-1e-8
  info=information(point,x,X);rec.update(info);assert info["passed"],"Native information prerequisite failed"
  save("CONFIG.json",dict(N=250,L=24,D=6,K=3,levels=levels,reported_cells="TAM four-facet matched numerical target only; no certification until R/production",mean_free=True,variance_free=True,nodes=np.linspace(-6,6,61).tolist(),variance_floor=.001))
  rec["probability_nodes"]=np.linspace(-6,6,61).tolist()
  variance=np.exp(point[-1]);rec["quadrature_weights"]=(.2*np.exp(-.5*(np.linspace(-6,6,61)-point[-2])**2/variance)/np.sqrt(2*np.pi*variance)).tolist()
  from scipy.special import softmax
  D=X.shape[1];tau=contrast(3)@point[D:D+2]
  rec["probability"]=softmax((np.linspace(-6,6,61)[:,None,None]-(X@point[:D])[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)],axis=2).tolist()
  rec["passed"]=True
 except Exception:rec["error"]=traceback.format_exc()
 rec["CPU_seconds"]=time.process_time()-start;save("NATIVE_RAW.json",rec);print("THIRD_MFRM_NATIVE="+json.dumps({k:v for k,v in rec.items()if k not in("Hessian","covariance","probability")}),flush=True)
def run():
 for name,command,cap in(("Native",[sys.executable,__file__,"native"],45),("R",["Rscript","validation/global_output_closure/third_mfrm_uniform_reference.R",str(OUT)],120)):
  if name=="R"and not json.loads((OUT/"NATIVE_RAW.json").read_text()).get("passed"):break
  before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.perf_counter()
  def limit():resource.setrlimit(resource.RLIMIT_CPU,(cap,cap+1))
  result=dict(CPU_limit=cap)
  try:
   with(OUT/(name+".log")).open("w")as log:p=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=cap+60,preexec_fn=limit)
   result["returncode"]=p.returncode
  except subprocess.TimeoutExpired:result["timeout"]=True
  after=resource.getrusage(resource.RUSAGE_CHILDREN);result.update(CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.perf_counter()-t)
  save(name+"_EXECUTION.json",result);print("THIRD_MFRM_EXECUTION="+json.dumps(dict(phase=name,**result)),flush=True)
  if result.get("returncode")!=0:break
def compare():
 p=json.loads((OUT/"NATIVE_RAW.json").read_text());r=json.loads((OUT/"R_RAW.json").read_text())if(OUT/"R_RAW.json").exists()else{}
 rec=dict(passed=False,R_error=r.get("error"),Native_error=p.get("error"))
 if p.get("passed")and r.get("passed"):
  a=np.array(p["covariance"]);b=np.array(r["covariance"]);s=np.sqrt(np.diag(b));se=abs(np.sqrt(np.diag(a))-s);cg=float(np.max(abs(a-b)/np.outer(s,s)))
  gates=dict(R=bool(all(r["gates"].values())),SE=bool(np.all(se<=1e-5+.001*abs(s))),stdcov=cg<=.001)
  rec.update(passed=all(gates.values()),gates=gates,max_SE=float(max(se)),max_stdcov=cg)
 save("COMPARISON.json",rec);print("THIRD_MFRM_COMPARISON="+json.dumps(rec),flush=True)
if __name__=="__main__":{"native":native,"run":run,"compare":compare}[sys.argv[1]]()
