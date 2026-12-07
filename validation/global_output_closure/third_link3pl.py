"""One prospective new complete 3PL form pair; no old completed fits repeated."""
import json,os,resource,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
ROOT=Path("validation-output/master/third_link3pl");ROOT.mkdir(parents=True,exist_ok=True)
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,"tolist") else bool(x))+"\n")
def native(form):
 import mirt
 from validation.mega_scientific_closure.univariate_kernel import vector,information
 d=ROOT/form;d.mkdir(exist_ok=True);t=time.process_time()
 cfg=json.loads(Path("validation/global_output_closure/MASTER_THIRD_LINK3PL_PROTOCOL.json").read_text())
 rng=np.random.default_rng(cfg["seed_"+form]);N=cfg["N"];J=cfg["J"]
 a=np.array(cfg["true_a"]);b=np.array(cfg["true_b"]);c=np.array(cfg["true_c"])
 if form=="Y":a=a/1.15;b=1.15*b+.25
 theta=rng.normal(size=N);p=c+(1-c)*expit((theta[:,None]-b)*a);x=(rng.random((N,J))<p).astype(float)
 names=["M%03d"%(j+1)for j in range(J)];pd.DataFrame(x,columns=names).to_csv(d/"data.csv",index=False)
 q,w=np.polynomial.hermite.hermgauss(61);nodes=q*np.sqrt(2);weights=w/np.sqrt(np.pi)
 pd.DataFrame(dict(theta=nodes,weight=weights)).to_csv(d/"integration.csv",index=False)
 settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61)
 conf=dict(case="3PL",model="3PL",common=False,fixed=False,estimation="ML",design="link",form=form,n_categories=2,N=N,J=J,settings=settings,prior=None)
 save(d/"CONFIG.json",conf);result=dict(passed=False,new_native_calibrations=1)
 try:
  fit=mirt.fit_mirt(x,model="3PL",**settings,priors=None,compute_standard_errors=False)
  save(d/"NATIVE_FIT.json",fit.to_dict(include_standard_errors=False))
  result.update(converged=bool(fit.converged),iterations=fit.n_iterations)
  assert fit.converged,"Actual Native EM convergence gate failed"
  v=vector(conf,fit.model.parameters);assert len(v)==fit.n_parameters==3*J
  interior=bool(np.all((v[:J]>.1001)&(v[:J]<4.9999))and np.all(abs(v[J:2*J])<5.9999)and np.all((v[2*J:]>.0001)&(v[2*J:]<.4999)))
  result["interior"]=interior
  assert interior,"Actual Native point reached original parameter bound"
  info=information(conf,fit.model,x,nodes,weights,v);save(d/"Python_INFORMATION.json",info)
  result["information_preflight"]=info["preflight"];assert info["preflight"],"Actual Native stationarity/PD/conditioning/stability gate failed"
  assert abs(info["common_logLik"]-fit.log_likelihood)<=1e-6
  result["passed"]=True
 except Exception:result["error"]=traceback.format_exc()
 result["CPU_seconds"]=time.process_time()-t;save(d/"NATIVE_EXECUTION.json",result);print("THIRD_LINK_NATIVE="+json.dumps(dict(form=form,**result)),flush=True)
def bounded(command,seconds,name):
 before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter()
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(seconds,seconds+1))
 result=dict(command=command,CPU_limit=seconds)
 try:
  with(ROOT/(name+".log")).open("w")as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=seconds+60,preexec_fn=cap)
  result["returncode"]=r.returncode
 except subprocess.TimeoutExpired:result["timeout"]=True
 after=resource.getrusage(resource.RUSAGE_CHILDREN);result.update(CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.perf_counter()-start)
 save(ROOT/(name+"_EXECUTION.json"),result);print("THIRD_LINK_PROCESS="+json.dumps(result),flush=True)
 return result.get("returncode")==0
def campaign():
 for form in ("X","Y"):
  if not bounded([sys.executable,__file__,"native",form],120,"Native_"+form):break
  r=json.loads((ROOT/form/"NATIVE_EXECUTION.json").read_text())
  if not r["passed"]:break
 else:
  for form in ("X","Y"):
   if not bounded(["Rscript","validation/global_output_closure/third_link3pl_reference.R",str(ROOT/form)],240,"R_"+form):break
   p=ROOT/form/"R_INFORMATION.json"
   if not p.exists()or not json.loads(p.read_text()).get("passed"):break
def compare():
 records={};all_pass=True
 for form in ("X","Y"):
  d=ROOT/form;rec=dict(passed=False)
  try:
   p=json.loads((d/"Python_INFORMATION.json").read_text());r=json.loads((d/"R_INFORMATION.json").read_text());assert r.get("passed"),r.get("error")
   a=np.array(p["covariance"]);b=np.array(r["covariance"]);s=np.sqrt(np.diag(b))
   dg=abs(np.sqrt(np.diag(a))-s);cg=np.max(abs(a-b)/np.outer(s,s));pg=np.max(abs(np.array(p["probability"])-np.transpose(r["probability"],(1,0,2))))
   gates=dict(SE=bool(np.all(dg<=1e-5+.001*abs(s))),stdcov=bool(cg<=.001),probability=bool(pg<=1e-10),
    center=bool(max(r["center_gap"],r["center_drift"],np.max(abs(np.array(r["center"])-p["center"])))<=1e-12),Jacobian=bool(r["Jacobian_gap"]<=1e-8),
    score=bool(r["score"]<=1e-5),condition=bool(r["condition"]<=1e8),stability=bool(r["stability"]<=.001))
   rec.update(passed=all(gates.values()),gates=gates,max_SE=float(max(dg)),max_stdcov=float(cg),max_probability=float(pg))
  except Exception as e:rec["error"]=str(e)
  records[form]=rec;all_pass=all_pass and rec["passed"]
 save(ROOT/"COMPARISON.json",dict(passed=all_pass,forms=records));print("THIRD_LINK_FORMS="+json.dumps(dict(passed=all_pass,forms=records)),flush=True)
if __name__=="__main__":
 if sys.argv[1]=="native":native(sys.argv[2])
 elif sys.argv[1]=="run":campaign()
 elif sys.argv[1]=="compare":compare()
