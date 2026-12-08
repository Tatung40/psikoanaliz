"""BINARY_PARTIAL_WALD_V1 pilot: 1 dataset/profile, ML+MAP, analytic vs production kernel, unchanged R reference."""
import json,os,resource,subprocess,sys,time,traceback,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
ROOT=Path("validation-output/master/binwald_pilot");ROOT.mkdir(parents=True,exist_ok=True)
PROTOCOL=json.loads(Path("validation/global_output_closure/MASTER_BINWALD_PROTOCOL.json").read_text())
PROFILES=("1PL_fixed","1PL_common","2PL")
def scalar(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 raise TypeError(type(x).__name__)
def save(p,x):
 tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(x,indent=2,allow_nan=False,default=scalar)+"\n");tmp.replace(p)
def spec(case):
 r=PROTOCOL["registered_profiles"][case];N,J=r["N"],r["J"];v=np.asarray(r["truth"],float)
 if case=="1PL_fixed":a,b=np.ones(J),v
 elif case=="1PL_common":a,b=np.repeat(v[0],J),v[1:]
 else:a,b=v[:J],v[J:]
 mask=np.random.default_rng(2026120502).random((N,J))<.05
 return N,J,v,a,b,mask
def generate(case,seed):
 N,J,v,a,b,mask=spec(case);rng=np.random.default_rng(np.random.SeedSequence(seed))
 theta=rng.normal(size=N);P=1/(1+np.exp(-a[None,:]*(theta[:,None]-b[None,:])))
 x=(rng.random((N,J))<P).astype(float);x[mask]=np.nan
 return x
def fit(case,est,x):
 from core.irt_masked_univariate import fit_partial,SETTINGS
 model="2PL"if case=="2PL"else"1PL";return fit_partial(x,model=model,estimation=est,common_discrimination=case=="1PL_common",**SETTINGS)
def native(case,est):
 d=ROOT/(case+"_"+est);d.mkdir(exist_ok=True);result=dict(passed=False,case=case,estimation=est)
 try:
  from mirt.results.fit_result import FitResult
  from validation.mega_scientific_closure.univariate_kernel import vector,information as numerical
  from validation.global_output_closure.binwald_information import information
  i=PROFILES.index(case);seed=[20261208,7301,0,i];x=generate(case,seed);N,J=x.shape
  pd.DataFrame(x,columns=["I%02d"%(j+1)for j in range(J)]).to_csv(d/"data.csv",index=False)
  q,w=np.polynomial.hermite.hermgauss(61);q=q*np.sqrt(2);w=w/np.sqrt(np.pi)
  pd.DataFrame(dict(theta=q,weight=w)).to_csv(d/"integration.csv",index=False)
  t=time.process_time();o=fit(case,est,x);tf=time.process_time()-t
  cfg=dict(o.masked_profile);cfg["prior"]=None if est=="ML"else("b~N(0,2) per item"if case=="1PL_fixed"else"a~LogNormal(0,.5) per item; common-a preserves J-fold prior")
  save(d/"CONFIG.json",cfg);save(d/"CLAIM.json",dict(seed=seed,response_sha256=hashlib.sha256(x.tobytes()).hexdigest(),truth=PROTOCOL["registered_profiles"][case]["truth"]))
  assert o.fit.converged
  m=FitResult.from_dict(o.fit.to_dict(include_standard_errors=False)).model;v=vector(cfg,m.parameters)
  t=time.process_time();A=information(case,est,v,x,q,w);ta=time.process_time()-t
  save(d/"Python_INFORMATION.json",A);assert A["preflight"]and abs(A["common_logLik"]-o.fit.log_likelihood)<=1e-6
  t=time.process_time();B=numerical(cfg,m,x,q,w,v);tn=time.process_time()-t
  assert B["preflight"]
  C=np.asarray(A["covariance"]);V=np.asarray(B["covariance"]);s=np.sqrt(np.diag(V))
  gates=dict(SE=bool(np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*s)),stdcov=bool(np.max(abs(C-V)/np.outer(s,s))<=.001),objective=abs(A["common_objective"]-B["common_objective"])<=1e-8,probability=bool(np.max(abs(np.asarray(A["probability"])-np.asarray(B["probability"])[...,1]))<=1e-10)if np.asarray(B["probability"]).ndim==3 else True)
  result.update(gates=gates,fit_CPU=tf,analytic_CPU=ta,numerical_CPU=tn,max_SE_gap=float(np.max(abs(np.sqrt(np.diag(C))-s))),passed=all(gates.values()))
 except Exception:result["error"]=traceback.format_exc()[-1500:]
 save(d/"NATIVE_EXECUTION.json",result);print("BINWALD_NATIVE="+json.dumps(result,default=scalar),flush=True)
def command(args,cap,log):
 def limit():resource.setrlimit(resource.RLIMIT_CPU,(cap,cap+1))
 out=dict(CPU_cap=cap)
 try:
  with log.open("w")as f:r=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,preexec_fn=limit,timeout=cap+120)
  out["returncode"]=r.returncode
 except subprocess.TimeoutExpired:out["timeout"]=True
 return out
def run_one(key):
 case,est=key;d=ROOT/(case+"_"+est);d.mkdir(exist_ok=True)
 n=command([sys.executable,__file__,"native",case,est],60,d/"Native.log");res=dict(case=case,estimation=est,Native=n,R_attempted=False)
 f=d/"NATIVE_EXECUTION.json"
 if n.get("returncode")==0 and f.exists()and json.loads(f.read_text())["passed"]:
  res["R_attempted"]=True;res["R"]=command(["Rscript","validation/mega_scientific_closure/univariate_reference.R",str(d)],75,d/"R.log")
 return res
def run():
 before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.process_time()
 with ThreadPoolExecutor(max_workers=2)as pool:rs=list(pool.map(run_one,[(c,e)for c in PROFILES for e in("ML","MAP")]))
 after=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime+time.process_time()-t
 save(ROOT/"PILOT_EXECUTION.json",dict(records=rs,CPU_seconds=cpu));print("BINWALD_PILOT_EXECUTION="+json.dumps(dict(CPU_seconds=cpu,records=rs)),flush=True)
def compare():
 records={};g=PROTOCOL["pilot"]["gates"]
 for case in PROFILES:
  for est in("ML","MAP"):
   d=ROOT/(case+"_"+est);z=dict(passed=False)
   try:
    n=json.loads((d/"NATIVE_EXECUTION.json").read_text());a=json.loads((d/"Python_INFORMATION.json").read_text());r=json.loads((d/"R_INFORMATION.json").read_text())
    assert n["passed"],"native";assert r["passed"],r.get("error")
    C=np.asarray(a["covariance"]);V=np.asarray(r["covariance"]);s=np.sqrt(np.diag(V));diff=abs(np.sqrt(np.diag(C))-s)
    pa=np.asarray(a["probability"]);pr=np.asarray(r["probability"]);pr=pr[...,1]if pr.ndim==3 else pr
    if pr.shape!=pa.shape:pr=pr.T
    gates=dict(SE=bool(np.all(diff<=1e-5+.001*abs(s))),stdcov=bool(np.max(abs(C-V)/np.outer(s,s))<=g["standardized_covariance"]),probability=bool(np.max(abs(pa-pr))<=g["probability"]),center=bool(max(r["center_gap"],r["center_drift"],np.max(abs(np.asarray(r["center"])-a["center"])))<=g["center"]),Jacobian=r["Jacobian_gap"]<=g["Jacobian"],score=max(r["score"],a["score_per_person"])<=g["score_per_person"],condition=r["condition"]<=g["condition"],stability=r["stability"]<=g["Richardson_stability"],calibration=r["calibration_parameter_gap"]<=.001 and r["calibration_objective_gap"]<=.001,production_kernel=all(n["gates"].values()))
    z.update(passed=all(gates.values()),gates=gates,max_SE=float(diff.max()),max_stdcov=float(np.max(abs(C-V)/np.outer(s,s))),per_dataset_CPU=n["fit_CPU"]+n["analytic_CPU"])
   except Exception as e:z["error"]=str(e)[:500]
   records[case+"_"+est]=z
 ex=json.loads((ROOT/"PILOT_EXECUTION.json").read_text())
 pred={c:1.5*sum(records[c+"_"+e].get("per_dataset_CPU",np.inf)for e in("ML","MAP"))*5000+120 for c in PROFILES}
 out=dict(schema=1,source=os.environ.get("GITHUB_SHA"),run=os.environ.get("GITHUB_RUN_ID"),records=records,pilot_CPU_seconds=ex["CPU_seconds"],confirmation_prediction=pred,passed=all(z["passed"]for z in records.values()),confirmation_MC_datasets=0)
 save(ROOT/"COMPARISON.json",out);print("BINWALD_PILOT_COMPARISON="+json.dumps(out,default=scalar),flush=True)
if __name__=="__main__":
 if sys.argv[1]=="native":native(sys.argv[2],sys.argv[3])
 elif sys.argv[1]=="run":run()
 elif sys.argv[1]=="compare":compare()
