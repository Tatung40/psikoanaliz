"""MAP4PL_PARTIAL_CURVATURE_V1: one native fit, exact Louis information, independent R reference."""
import json,os,resource,subprocess,sys,time,traceback,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path("validation-output/map4pl");D=ROOT/"item";D.mkdir(parents=True,exist_ok=True)
def scalar(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def save(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False,default=scalar)+"\n")
def data():
 src="tests/fixtures/irt_b11/data_irt4pl_ok.csv";b=Path(src).read_bytes();assert hashlib.sha256(b).hexdigest()=="ff503e39dfe0ac2c7683c10158248305280070b17133548fd6e43f6ab413ae4c"
 x=pd.read_csv(src).astype(float);mask=np.random.default_rng(2026120502).random(x.shape)<.05;return x.mask(mask)
def native():
 res=dict(passed=False)
 try:
  import mirt
  from importlib.metadata import version
  from mirt.estimation.priors import default_priors
  from validation.global_output_closure.map4pl_information import information
  assert version("mirt")=="1.2.0"
  x=data();X=x.to_numpy();N,J=X.shape;assert(N,J)==(3000,12)and not np.isnan(X).all(0).any()
  x.to_csv(D/"data.csv",index=False)
  q,w=np.polynomial.hermite.hermgauss(61);q=q*np.sqrt(2);w=w/np.sqrt(np.pi);pd.DataFrame(dict(theta=q,weight=w)).to_csv(D/"integration.csv",index=False)
  save(D/"CONFIG.json",dict(case="4PL",model="4PL",fixed=False,common=False,estimation="MAP",n_categories=2,prior="a~LogNormal(0,.5), b~N(0,2), c~Beta(2,8), d~Beta(8,2) (mirt1.2 default_priors('4PL'))"))
  t=time.process_time();fit=mirt.fit_mirt(X,model="4PL",priors=default_priors("4PL"),n_quadpts=61,tol=1e-10,max_iter=50000,compute_standard_errors=False);res["fit_CPU"]=time.process_time()-t
  m=fit.model;pr=m.parameters;v=np.r_[pr["discrimination"],pr["difficulty"],pr["guessing"],pr["upper"]].astype(float)
  res.update(converged=bool(fit.converged),iterations=int(fit.n_iterations),n_parameters=int(fit.n_parameters),native_logLik=float(fit.log_likelihood),latent_mean=getattr(fit,"latent_mean",None),center=v)
  save(D/"NATIVE_ITEM_POINT.json",dict(parameters={k:np.asarray(z)for k,z in pr.items()},converged=fit.converged,iterations=fit.n_iterations,logLik=fit.log_likelihood))
  assert fit.converged and fit.n_parameters==48 and all(np.asarray(m.free_parameter_masks[k]).all()for k in("discrimination","difficulty","guessing","upper"))
  t=time.process_time();z=information(v,X,q,w);res["information_CPU"]=time.process_time()-t
  pn=np.asarray(m.probability(q[:,None]),float);pn=pn[...,1]if pn.ndim==3 else pn
  res["probability_identity"]=float(np.max(abs(np.asarray(z["probability"])-pn)))
  res["logLik_identity"]=dict(ll=abs(z["common_logLik"]-fit.log_likelihood),ll_plus_prior=abs(z["common_objective"]-fit.log_likelihood))
  save(D/"Python_INFORMATION.json",z)
  res.update(preflight=z["preflight"],score=z["score_per_person"],condition=z.get("condition"),stability=z.get("information_stability"),identity=z.get("Louis_Richardson_identity"),interior=z.get("interior"))
  res["passed"]=bool(z["preflight"]and res["probability_identity"]<=1e-10 and min(res["logLik_identity"].values())<=1e-6)
 except Exception:res["error"]=traceback.format_exc()[-1500:]
 save(D/"NATIVE_EXECUTION.json",res);print("MAP4PL_NATIVE="+json.dumps(res,default=scalar),flush=True)
def command(args,cap,log):
 def lim():resource.setrlimit(resource.RLIMIT_CPU,(cap,cap+1))
 o=dict(CPU_cap=cap)
 try:
  with log.open("w")as f:r=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,preexec_fn=lim,timeout=cap*2+120)
  o["returncode"]=r.returncode
 except subprocess.TimeoutExpired:o["timeout"]=True
 return o
def run():
 b=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.process_time()
 n=command([sys.executable,__file__,"native"],300,D/"Native.log");ex=dict(Native=n,R_attempted=False)
 f=D/"NATIVE_EXECUTION.json"
 if n.get("returncode")==0 and f.exists()and json.loads(f.read_text())["passed"]:
  ex["R_attempted"]=True;ex["R"]=command(["Rscript","validation/global_output_closure/map4pl_reference.R",str(D)],900,D/"R.log")
 a=resource.getrusage(resource.RUSAGE_CHILDREN);ex["CPU_seconds"]=a.ru_utime+a.ru_stime-b.ru_utime-b.ru_stime+time.process_time()-t
 save(ROOT/"EXECUTION.json",ex);print("MAP4PL_EXECUTION="+json.dumps(ex),flush=True)
def compare():
 g=json.load(open("validation/global_output_closure/MAP4PL_PROTOCOL.json"))["gates"];z=dict(passed=False)
 try:
  n=json.loads((D/"NATIVE_EXECUTION.json").read_text());a=json.loads((D/"Python_INFORMATION.json").read_text())
  assert n["passed"],"native gates failed"
  r=json.loads((D/"R_INFORMATION.json").read_text());assert r["passed"],r.get("error")
  C=np.asarray(a["covariance"]);V=np.asarray(r["covariance"]);s=np.sqrt(np.diag(V));diff=abs(np.sqrt(np.diag(C))-s)
  pa=np.asarray(a["probability"]);pr=np.asarray(r["probability"],float);pr=pr[...,1]if pr.ndim==3 else pr
  if pr.shape!=pa.shape:pr=pr.T
  gates=dict(SE=bool(np.all(diff<=1e-5+.001*s)),standardized_covariance=bool(np.max(abs(C-V)/np.outer(s,s))<=g["standardized_covariance"]),probability=bool(np.max(abs(pa-pr))<=g["probability"]),center=bool(max(r["center_gap"],r["center_drift"],np.max(abs(np.asarray(r["center"])-a["center"])))<=g["center"]),Jacobian=r["Jacobian_gap"]<=g["Jacobian"],score=max(r["score"],a["score_per_person"])<=g["score_per_person"],condition=r["condition"]<=g["condition"]and a["condition"]<=g["condition"],stability=r["stability"]<=g["Richardson_stability"],calibration=r["calibration_parameter_gap"]<=g["calibration_parameter"]and r["calibration_objective_gap"]<=g["calibration_objective"],interior=bool(a["interior"]),native=bool(n["passed"]))
  z.update(passed=all(gates.values()),gates=gates,max_SE_gap=float(diff.max()),max_stdcov=float(np.max(abs(C-V)/np.outer(s,s))),max_probability=float(np.max(abs(pa-pr))),R_calibration_parameter_gap=r["calibration_parameter_gap"],R_calibration_objective_gap=r["calibration_objective_gap"],SE=np.sqrt(np.diag(C)))
 except Exception as e:z["error"]=str(e)[:800]
 ex=json.loads((ROOT/"EXECUTION.json").read_text());z["CPU_seconds"]=ex["CPU_seconds"];z["source"]=os.environ.get("GITHUB_SHA");z["run"]=os.environ.get("GITHUB_RUN_ID")
 for k in("R_CALIBRATION_DIAGNOSTICS.json","R_OPTIM_RAW.json"):
  p=D/k
  if p.exists():
   q=json.loads(p.read_text());q.pop("mask",None);z[k]=q
 save(ROOT/"COMPARISON.json",z);print("MAP4PL_COMPARISON="+json.dumps(z,default=scalar),flush=True)
if __name__=="__main__":{"native":native,"run":run,"compare":compare}[sys.argv[1]]()
