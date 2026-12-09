"""LINK3PL_NEW_INSTANCE_V1: one new matched complete 3PL form pair + unchanged HB/SL link references."""
import json,os,resource,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
ROOT=Path("validation-output/link3pl_instance");ROOT.mkdir(parents=True,exist_ok=True)
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,"tolist") else bool(x))+"\n")
def native(form):
 import mirt
 from validation.mega_scientific_closure.univariate_kernel import vector,information
 d=ROOT/form;d.mkdir(exist_ok=True);t=time.process_time()
 cfg=json.loads(Path("validation/global_output_closure/LINK3PL_INSTANCE_PROTOCOL.json").read_text())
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
 result["CPU_seconds"]=time.process_time()-t;save(d/"NATIVE_EXECUTION.json",result);print("LINK3PL_INSTANCE_NATIVE="+json.dumps(dict(form=form,**result)),flush=True)
def bounded(command,seconds,name):
 before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter()
 def cap():resource.setrlimit(resource.RLIMIT_CPU,(seconds,seconds+1))
 result=dict(command=command,CPU_limit=seconds)
 try:
  with(ROOT/(name+".log")).open("w")as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=seconds+60,preexec_fn=cap)
  result["returncode"]=r.returncode
 except subprocess.TimeoutExpired:result["timeout"]=True
 after=resource.getrusage(resource.RUSAGE_CHILDREN);result.update(CPU_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,wall_seconds=time.perf_counter()-start)
 save(ROOT/(name+"_EXECUTION.json"),result);print("LINK3PL_INSTANCE_PROCESS="+json.dumps(result),flush=True)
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
 save(ROOT/"COMPARISON.json",dict(passed=all_pass,forms=records));print("LINK3PL_INSTANCE_FORMS="+json.dumps(dict(passed=all_pass,forms=records)),flush=True)
def link_prepare():
 from validation.mega_scientific_closure.link_kernel import covariance
 out=ROOT/"link";d=out/"3PL";d.mkdir(parents=True,exist_ok=True);rec=dict(passed=False)
 try:
  comp=json.loads((ROOT/"COMPARISON.json").read_text());assert comp["passed"],"form prerequisites failed"
  P=[json.loads((ROOT/f/"Python_INFORMATION.json").read_text())for f in("X","Y")];J=json.loads((ROOT/"X"/"CONFIG.json").read_text())["J"]
  vs=[np.asarray(p["center"])for p in P];covs=[np.asarray(p["covariance"])for p in P]
  inputs=dict(case="3PL",J=J,centers=[v.tolist()for v in vs],covariances=[v.tolist()for v in covs],parameter_order="a,b,c",independent_forms=True,cross_form_covariance="zero justified by prospective independent disjoint synthetic cohorts",full_joint_ML=True,GH61=True,anchors=[f"M{j+1:03}"for j in range(J)])
  (d/"INPUT.json").write_text(json.dumps(inputs,indent=2)+"\n");res={}
  for method in("haebara","stocking-lord"):
   z=covariance(*vs,*covs,J,method,fixed=False,three=True);res[method]={k:v.tolist()if hasattr(v,"tolist")else v for k,v in z.items()}
  (d/"Python.json").write_text(json.dumps(res,indent=2)+"\n");rec["passed"]=True
 except Exception:rec["error"]=traceback.format_exc()[-1500:]
 save(out/"PREREQUISITES.json",rec);print("LINK3PL_INSTANCE_LINK_PREP="+json.dumps(rec),flush=True)
 if rec["passed"]:bounded(["Rscript","validation/mega_scientific_closure/link_reference.R",str(out)],60,"R_link")
def link_compare():
 from validation.mega_scientific_closure.link_kernel import gradient
 d=ROOT/"link"/"3PL";rec=dict(passed=False)
 try:
  P=json.loads((d/"Python.json").read_text());R=json.loads((d/"R_RAW.json").read_text());cfg=json.loads((d/"INPUT.json").read_text());assert R["passed"],R.get("error")
  methods={}
  for key,p in P.items():
   r=R["methods"][key];V=np.asarray(r["covariance"]);C=np.asarray(p["covariance"]);s=np.sqrt(np.diag(V));act=np.flatnonzero(s>0);std=float(np.max(abs(C-V)[np.ix_(act,act)]/(s[act,None]*s[None,act])));se=float(np.max(abs(np.sqrt(np.diag(C))-s)))
   score=float(np.max(abs(gradient([r["B"],r["A"]],*cfg["centers"],cfg["J"],key,False,True))));point=max(abs(p["A"]-r["A"]),abs(p["B"]-r["B"]))
   gates=dict(point=point<=1e-5,SE=bool(np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*abs(s))),covariance=std<=.001,R_objective_stationarity=score<=1e-5,native_stability=p["stability"]<=.001,matched_sampling_covariance=cfg["full_joint_ML"]and cfg["independent_forms"])
   methods[key]=dict(passed=all(gates.values()),gates=gates,A=p["A"],B=p["B"],SE_A=float(np.sqrt(C[0,0])),SE_B=float(np.sqrt(C[1,1])),Cov_AB=float(C[0,1]),point_max=point,SE_max=se,standardized_covariance_max=std,R_score=score)
  rec.update(methods=methods,passed=all(v["passed"]for v in methods.values()))
 except Exception:rec["error"]=traceback.format_exc()[-1500:]
 save(ROOT/"LINK_COMPARISON.json",rec);print("LINK3PL_INSTANCE_LINK="+json.dumps(rec),flush=True)
if __name__=="__main__":
 if sys.argv[1]=="native":native(sys.argv[2])
 elif sys.argv[1]=="run":campaign()
 elif sys.argv[1]=="compare":compare()
 elif sys.argv[1]=="link":link_prepare();link_compare()
