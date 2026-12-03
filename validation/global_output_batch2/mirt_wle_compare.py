"""One independent 2D WLE reference batch at archived coefficients; never calibrates."""
import hashlib,json,os,subprocess,time,traceback,sys
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from core.irt_mirt_scoring import scoring_fit
from validation.mirt_cfa_phase2.runner import reference_parameter_payload
from validation.global_output_batch2.mirt_wle_kernel import objective,estimate
ROOT=Path(__file__).resolve().parents[2]
def dump(p,x):
 Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.tolist()if isinstance(v,np.ndarray)else v.item()if isinstance(v,np.generic)else str(v))+"\n")
def audit(t,x,a,b):
 value,g,H=objective(t,x,a,b);checks=[]
 for h in(1e-4,5e-5):
  eye=np.eye(len(t))*h
  gn=np.array([(objective(t+d,x,a,b)[0]-objective(t-d,x,a,b)[0])/(2*h)for d in eye])
  hn=np.column_stack([(objective(t+d,x,a,b)[1]-objective(t-d,x,a,b)[1])/(2*h)for d in eye])
  checks.append(dict(step=h,score_error=float(max(abs(g-gn))),Hessian_error=float(np.max(abs(H-hn)))))
 return checks
def run(out,cached=False,refresh_reference=False):
 out=Path(out);out.mkdir(parents=True,exist_ok=cached);start=time.perf_counter()
 frozen=json.loads((ROOT/"validation/mirt_numerical_closure/MICRO_EVIDENCE.json").read_text());cases={}
 for name in("M255_fixed","EFA_fixed"):
  d=out/name;d.mkdir(exist_ok=cached)
  wanted=("settings.json","Python/fit.json","evaluate_saved/parameters.csv","evaluate_saved/metadata.json","data.csv","ids.csv")
  for rel in wanted:
   key=name+"/"+rel;text=frozen["files"][key];assert hashlib.sha256(text.encode()).hexdigest()==frozen["sha256"][key]
   p=d/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
  native=FitResult.from_dict(json.loads((d/"Python/fit.json").read_text()))
  pars=pd.read_csv(d/"evaluate_saved/parameters.csv");meta=json.loads((d/"evaluate_saved/metadata.json").read_text())
  payload=native.to_dict(include_standard_errors=False)
  payload["parameters"]=reference_parameter_payload("GPCM",pars[["a1","a2"]],pars.filter(regex="^d"))
  payload["latent_covariance"]=meta["covariance"];fixed=FitResult.from_dict(payload);sf=scoring_fit(fixed)
  x=pd.read_csv(d/"data.csv").to_numpy();a=sf.model.parameters["discrimination"];b=sf.model.parameters["steps"]
  before=json.dumps(fixed.to_dict(include_standard_errors=False),sort_keys=True)
  checks=audit(np.array([.23,-.41]),x[0],a,b)
  assert all(c["score_error"]<=1e-5 and c["Hessian_error"]<=1e-4 for c in checks),checks
  records=[];runtime=[]
  if cached:records=json.loads((d/"Python.json").read_text())
  else:
   for row in x:
    tick=time.perf_counter();rec=estimate(row,a,b);runtime.append(time.perf_counter()-tick);records.append(rec)
  assert before==json.dumps(fixed.to_dict(include_standard_errors=False),sort_keys=True)
  dump(d/"Python.json",records)
  cases[name]=(x,a,b,records,checks,runtime)
 if not cached or refresh_reference:
  with(out/"R_stdout.log").open("w")as so,(out/"R_stderr.log").open("w")as er:
   status=subprocess.run(["Rscript",str(Path(__file__).with_name("mirt_wle_reference.R")),str(out)],stdout=so,stderr=er,timeout=240)
  assert status.returncode==0,(out/"R_stderr.log").read_text()[-2000:]
 report=dict(protocol_commit="a73aa330cbcdb6621eeb84ad83aacf066781f5d8",item_calibrations=0,Monte_Carlo=0,cases={})
 for name,(x,a,b,records,checks,runtime)in cases.items():
  d=out/name;rr=pd.read_csv(d/"R_scores.csv");rc=pd.read_csv(d/"R_covariance.csv").Value.to_numpy().reshape(len(x),2,2)
  rd=json.loads((d/"R_report.json").read_text());probability_error=None
  if (d/"R_probability.json").exists():
   grid=pd.read_csv(d/"R_grid.csv").to_numpy();rp=np.asarray(json.loads((d/"R_probability.json").read_text())).transpose(1,0,2)
   native=FitResult.from_dict(json.loads((d/"Python/fit.json").read_text()));pars=pd.read_csv(d/"evaluate_saved/parameters.csv")
   payload=native.to_dict(include_standard_errors=False);payload["parameters"]=reference_parameter_payload("GPCM",pars[["a1","a2"]],pars.filter(regex="^d"))
   fixed=scoring_fit(FitResult.from_dict(payload));probability_error=float(np.max(abs(fixed.model.probability(grid)-rp)))
  pt=np.array([r["theta"]for r in records]);pc=np.array([r["covariance"]for r in records])
  rt=rr[["F1","F2"]].to_numpy();rs=rr[["SE_F1","SE_F2"]].to_numpy()
  rgrad=np.full(len(x),np.nan);rvalue=np.full(len(x),np.nan)
  for i,(row,t)in enumerate(zip(x,rt)):
   if not np.isfinite(t).all():continue
   try:
    v,g,H=objective(t,row,a,b);rgrad[i]=float(max(abs(t-np.clip(t-g,-6,6))));rvalue[i]=v
   except ValueError:continue
  validrows=(np.isfinite(pt).all(1)&np.isfinite(rt).all(1)&np.isfinite(rs).all(1)&np.isfinite(pc).all(axis=(1,2))&np.isfinite(rc).all(axis=(1,2))&np.isfinite(rgrad))
  def maximum(v):return float(np.max(abs(v)))if np.size(v)and np.isfinite(v).all()else None
  td=maximum(pt[validrows]-rt[validrows]);sd=maximum(np.sqrt(np.diagonal(pc,axis1=1,axis2=2))[validrows]-rs[validrows])
  cd=maximum((pc[validrows]-rc[validrows])/(rs[validrows,:,None]*rs[validrows,None,:]))
  vd=maximum(np.array([r["objective"]for r in records])[validrows]-rvalue[validrows])
  codes=pd.to_numeric(pd.Series(rd["convergence_codes"]),errors="coerce").to_numpy(float)
  goodR=validrows&np.isin(codes,[1,2])&(np.where(np.isfinite(rgrad),rgrad,np.inf)<=1e-5)&(np.max(abs(np.where(np.isfinite(rt),rt,np.inf)),axis=1)<6-1e-4)
  for i in np.flatnonzero(goodR):
   eig=np.linalg.eigvalsh(rc[i]);goodR[i]=bool(eig[0]>0 and eig[-1]/eig[0]<=1e8)
  valid=bool(all(r["valid"]for r in records)and goodR.all())
  gates=dict(probability=probability_error is not None and probability_error<=1e-10,convergence_KKT=valid,theta=td is not None and td<=.001,covariance=cd is not None and cd<=.001,uncertainty=bool(validrows.all()and np.all(abs(np.sqrt(np.diagonal(pc,axis1=1,axis2=2))-rs)<=1e-5+.001*abs(rs))),objective=vd is not None and vd<=1e-8,parameters=rd["parameter_drift"]<=1e-12)
  report["cases"][name]=dict(passed=all(gates.values()),gates=gates,rows=len(x),finite_diagnostic_rows=int(validrows.sum()),theta_max=td,uncertainty_max=sd,standardized_covariance_max=cd,objective_max=vd,Python_KKT_max=max(r["KKT"]for r in records),R_KKT_max=maximum(rgrad[validrows]),Python_refusals=sum(not r["valid"]for r in records),R_refusal_rows=(np.flatnonzero(~goodR)+1).tolist(),R=rd,derivative_audit=checks,median_seconds=float(np.median(runtime))if runtime else None,p95_seconds=float(np.quantile(runtime,.95))if runtime else None,source_cache_reused=cached,probability_max=probability_error,no_certification_from_selected_rows=True)
 report["seconds"]=time.perf_counter()-start;report["passed"]=all(c["passed"]for c in report["cases"].values());dump(out/"REPORT.json",report)
 files={str(p.relative_to(out)):p.read_text()for p in out.rglob("*")if p.is_file()and p.suffix in(".json",".csv",".log")and p.stat().st_size<1000000}
 dump(out/"EVIDENCE.json",dict(report=report,files=files,sha256={k:hashlib.sha256(v.encode()).hexdigest()for k,v in files.items()}))
 safe=json.loads(json.dumps(report))
 for c in safe["cases"].values():
  c["R_refusal_count"]=len(c.pop("R_refusal_rows",[]))
  codes=c["R"].pop("convergence_codes",[])
  c["R"]["convergence_code_counts"]={str(v):codes.count(v)for v in set(codes)}
 dump(out/"AGGREGATE.json",safe)
 print("B2_WLE_REPORT="+json.dumps(safe,allow_nan=False))
 return 0 if report["passed"]else 1
if __name__=="__main__":
 try:raise SystemExit(run(sys.argv[1],cached="--cached" in sys.argv,refresh_reference="--refresh-reference" in sys.argv))
 except Exception:
  Path(sys.argv[1]).mkdir(exist_ok=True,parents=True);Path(sys.argv[1],"FAILURE.txt").write_text(traceback.format_exc());raise
