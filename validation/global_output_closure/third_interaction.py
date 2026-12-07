"""One new interaction mechanism; old successful TAM base calibration reused."""
import hashlib,json,os,resource,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
from core import mfrm as M
from validation.global_output_closure.third_mfrm_uniform_kernel import contrast,evaluate,fit,information
PROFILE=os.environ.get("MFRM_INTERACTION_PROFILE","complete");OUT=Path("validation-output/master/third_interaction")/PROFILE;OUT.mkdir(parents=True,exist_ok=True)
def save(d,n,v):(d/n).write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.tolist()if hasattr(x,"tolist")else bool(x))+"\n")
def native():
 start=time.process_time();result=dict(passed=False,new_Native_fits=0)
 try:
  data=pd.read_csv("examples/mfrm/interaction_bias.csv");d,report=M.prepare(data,"person_id","item_id","rater_id","score")
  fields=["item","rater"];levels=[sorted(d[f].unique())for f in fields];assert list(map(len,levels))==[4,3]
  contexts=pd.MultiIndex.from_product(levels,names=fields);x=d.pivot(index="person",columns=fields,values="score").reindex(columns=contexts).to_numpy(float,copy=True)
  assert x.shape==(300,12)and np.isfinite(x).all()
  if PROFILE=="missing":x[(np.arange(300)[:,None]+2*np.arange(12)[None,:])%5==0]=np.nan
  C1,C2=contrast(4),contrast(3);XB=np.array([np.r_[C1[i],C2[r]]for i in range(4)for r in range(3)]);XI=np.array([np.r_[XB[j],np.kron(C2[r],C1[i])]for j,(i,r)in enumerate((i,r)for i in range(4)for r in range(3))])
  geom=json.loads(Path("validation/global_output_closure/MASTER_THIRD_TAM_INTERACTION_DESIGN.json").read_text());assert geom["Native_TAM_map"]["max_absolute_gap"]==0
  basepath=Path("validation/mfrm/tam_output/interaction_bias");params=M.unpack(pd.read_csv(basepath/"parameters.csv"),["rater"]);summary=pd.read_csv(basepath/"summary.csv").set_index("key").value.to_dict()
  vb=np.r_[list(params["item"][lv]for lv in levels[0][:-1]),list(params["rater"][lv]for lv in levels[1][:-1]),np.array(params["tau"])[:-1],float(summary["mean"]),np.log(float(summary["variance"]))]
  assert summary["converged"]==1 and summary["iterations"]<summary["maxiter"]
  records={}
  for kind,X in(("base",XB),("interaction",XI)):
   root=OUT/kind;root.mkdir(exist_ok=True);pd.DataFrame(x).to_csv(root/"data.csv",header=False,index=False);np.savetxt(root/"design.csv",X,delimiter=",")
   rec=dict(passed=False,archived_TAM_converged=bool(summary["converged"]),archived_base_reused=bool(kind=="base"and PROFILE=="complete"))
   if kind=="base"and PROFILE=="complete":
    point=vb.copy();rec.update(center=point.tolist(),converged=True,iterations=int(summary["iterations"]),logLik=evaluate(point,x,X),initial_logLik=evaluate(point,x,X),new_Native_fits=0)
    save(root,"NATIVE_CALIBRATION_RAW.json",rec)
    assert abs(rec["logLik"]-summary["loglik"])<=1e-5,"Archived actual TAM target identity failed"
   else:
    if kind=="base":initial=np.r_[np.zeros(5),-.7,0.,0.,0.]
    else:initial=np.r_[vb[:5],np.zeros(6),vb[5:]]
    result["new_Native_fits"]+=1;rec.update(fit(x,X,initial));rec["new_Native_fits"]=1;save(root,"NATIVE_CALIBRATION_RAW.json",rec);point=np.array(rec["center"]);assert rec["converged"]
   rec.update(information(point,x,X));save(root,"NATIVE_RAW.json",rec);assert rec["passed"]and np.exp(point[-1])>.0011
   if kind=="base":vb=point.copy();baseLL=rec["logLik"]
   else:assert rec["logLik"]>=baseLL-1e-8
   nodes=np.linspace(-6,6,61);D=X.shape[1];tau=contrast(3)@point[D:D+2]
   from scipy.special import softmax
   rec.update(probability_nodes=nodes.tolist(),probability=softmax((nodes[:,None,None]-(X@point[:D])[None,:,None])*np.arange(4)-np.r_[0,np.cumsum(tau)],axis=2).tolist(),
      quadrature_weights=(.2*np.exp(-.5*(nodes-point[-2])**2/np.exp(point[-1]))/np.sqrt(2*np.pi*np.exp(point[-1]))).tolist())
   save(root,"NATIVE_RAW.json",rec);records[kind]={k:v for k,v in rec.items()if k not in("Hessian","covariance","probability","quadrature_weights")};result["records"]=records
  gamma=contrast(3);G=np.kron(gamma,contrast(4));full=records["interaction"];v=np.array(full["center"]);V=np.array(json.loads((OUT/"interaction/NATIVE_RAW.json").read_text())["covariance"])
  save(OUT,"NATIVE_INTERACTION.json",dict(gamma=(G@v[5:11]).tolist(),covariance=(G@V[5:11,5:11]@G.T).tolist(),LR=2*(records["interaction"]["logLik"]-records["base"]["logLik"]),df=6,p_value=None))
  result["passed"]=True
 except Exception:result["error"]=traceback.format_exc()
 result["CPU_seconds"]=time.process_time()-start;save(OUT,"NATIVE_EXECUTION_DETAIL.json",result);print("THIRD_INTERACTION_NATIVE="+json.dumps({k:v for k,v in result.items()if k!="records"}),flush=True)
def run():
 for phase,cmd,limit in(("Native",[sys.executable,__file__,"native"],75),("R",["Rscript","validation/global_output_closure/third_interaction_reference.R",str(OUT)],180)):
  if phase=="R"and not json.loads((OUT/"NATIVE_EXECUTION_DETAIL.json").read_text()).get("passed"):break
  before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.perf_counter()
  def cap():resource.setrlimit(resource.RLIMIT_CPU,(limit,limit+1))
  z=dict(CPU_limit=limit)
  try:
   with(OUT/(phase+".log")).open("w")as log:p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=limit+60,preexec_fn=cap)
   z["returncode"]=p.returncode
  except subprocess.TimeoutExpired:z["timeout"]=True
  after=resource.getrusage(resource.RUSAGE_CHILDREN);z.update(CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.perf_counter()-t)
  save(OUT,phase+"_EXECUTION.json",z);print("THIRD_INTERACTION_EXECUTION="+json.dumps(dict(profile=PROFILE,phase=phase,**z)),flush=True)
  if z.get("returncode")!=0:break
def compare():
 rec=dict(passed=False,models={})
 try:
  for kind in("base","interaction"):
   p=json.loads((OUT/kind/"NATIVE_RAW.json").read_text());r=json.loads((OUT/kind/"R_RAW.json").read_text());assert r["passed"]
   a=np.array(p["covariance"]);b=np.array(r["covariance"]);s=np.sqrt(np.diag(b));se=abs(np.sqrt(np.diag(a))-s);cov=float(np.max(abs(a-b)/np.outer(s,s)))
   gates=dict(R=bool(all(r["gates"].values())),SE=bool(np.all(se<=1e-5+.001*abs(s))),stdcov=cov<=.001)
   rec["models"][kind]=dict(passed=all(gates.values()),gates=gates,max_SE=float(max(se)),max_stdcov=cov)
  py=json.loads((OUT/"NATIVE_INTERACTION.json").read_text());r=json.loads((OUT/"R_INTERACTION.json").read_text())
  a=np.array(py["covariance"]);b=np.array(r["covariance"]);s=np.sqrt(np.diag(b));se=abs(np.sqrt(np.diag(a))-s);cov=float(np.max(abs(a-b)/np.outer(s,s)))
  gap=float(np.max(abs(np.array(py["gamma"])-r["gamma_at_independent_optimum"])))
  gates=dict(gamma_parameter=gap<=1e-4,gamma_SE=bool(np.all(se<=1e-5+.001*abs(s))),gamma_stdcov=cov<=.001,LR=abs(py["LR"]-r["LR"])<=1e-5,TAM_Jacobian=r["Jacobian_gap"]<=1e-8)
  rec.update(passed=bool(all(z["passed"]for z in rec["models"].values())and all(gates.values())),interaction_gates=gates,gamma_parameter_gap=gap,gamma_SE_max=float(max(se)),gamma_stdcov_max=cov,LR_gap=abs(py["LR"]-r["LR"]),LR=py["LR"],no_p_or_CI_claim=True)
 except Exception:rec["error"]=traceback.format_exc()
 save(OUT,"COMPARISON.json",rec);print("THIRD_INTERACTION_COMPARISON="+json.dumps(rec),flush=True)
if __name__=="__main__":{"native":native,"run":run,"compare":compare}[sys.argv[1]]()
