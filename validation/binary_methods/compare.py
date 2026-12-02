"""One bounded actual R batch at immutable archived item parameters. No fitting."""
import hashlib,inspect,json,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import mirt
from importlib.metadata import version
from scipy.special import expit
from mirt.models.dichotomous import OneParameterLogistic,TwoParameterLogistic,ThreeParameterLogistic,FourParameterLogistic
ROOT=Path(__file__).resolve().parents[2]
MODELS=dict(zip(("1PL","2PL","3PL","4PL"),(OneParameterLogistic,TwoParameterLogistic,ThreeParameterLogistic,FourParameterLogistic)))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def native(model,p):
 obj=MODELS[model](len(p))
 params=dict(difficulty=p.b.to_numpy())
 if model!="1PL":params["discrimination"]=p.a.to_numpy()
 elif not np.array_equal(p.a.to_numpy(),np.ones(len(p))):raise ValueError("fixed 1PL requires unit slopes")
 if model in ("3PL","4PL"):params["guessing"]=p.c.to_numpy()
 if model=="4PL":params["upper"]=p.d.to_numpy()
 obj.set_parameters(**params);obj._is_fitted=True
 return obj
def run(out,cached_reference=None):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
 if cached_reference:
  import shutil
  shutil.copytree(Path(cached_reference),out,dirs_exist_ok=True)
 report=dict(versions={p:version(p) for p in ("mirt","numpy","scipy","pandas")},api=str(inspect.signature(mirt.fscores)),protocol_sha256=sha(Path(__file__).with_name("PROTOCOL.json")),models={},new_item_calibrations=0,monte_carlo=0)
 assert report["versions"]["mirt"]=="1.2.0"
 manifest=[]
 for model in MODELS:
  stem={"1PL":"irt1pl_ok","2PL":"irt2pl_ok","3PL":"irt3pl_ok","4PL":"irt4pl_ok"}[model];base=ROOT/"tests/fixtures"/("irt_b10" if model in ("1PL","2PL") else "irt_b11")
  source=base/("data_"+stem+".csv");coef=base/("py_items_"+stem+".csv")
  data=pd.read_csv(source);p=pd.read_csv(coef)
  if "c" not in p:p["c"]=0.
  if "d" not in p:p["d"]=1.
  folder=out/model;folder.mkdir(exist_ok=True)
  data.to_csv(folder/"calibration_data.csv",index=False);p.to_csv(folder/"items.csv",index=False)
  x=data.iloc[:32].to_numpy(float)
  partial=x[:4].copy()
  for i in range(4):partial[i,i::3]=np.nan
  x=np.vstack([x,np.zeros((1,len(p))),np.ones((1,len(p))),partial,np.full((1,len(p)),np.nan)])
  pd.DataFrame(x,columns=data.columns).to_csv(folder/"responses.csv",index=False)
  report["models"][model]=dict(data_sha256=sha(source),item_sha256=sha(coef),response_sha256=sha(folder/"responses.csv"),rows=len(x),methods={})
  manifest.append(dict(model=model))
 (out/"manifest.json").write_text(json.dumps(manifest))
 if not cached_reference:
  completed=subprocess.run(["Rscript",str(Path(__file__).with_name("reference.R")),str(out.resolve())],capture_output=True,text=True,timeout=180)
  (out/"R_stdout.txt").write_text(completed.stdout);(out/"R_stderr.txt").write_text(completed.stderr)
  if completed.returncode:raise RuntimeError("R batch failed; original stdout/stderr retained")
 for model in MODELS:
  folder=out/model;p=pd.read_csv(folder/"items.csv");x=pd.read_csv(folder/"responses.csv").to_numpy(float);obj=native(model,p)
  rr=json.loads((folder/"R_report.json").read_text());record=report["models"][model];record["R"]=rr
  pr=np.asarray(obj.probability(np.array([-2.,0.,2.])[:,None]))
  record["mapping_probability_max"]=float(np.max(abs(pr-pd.read_csv(folder/"R_probability.csv").to_numpy())))
  for method in ("EAP","MAP","ML","WLE","EAPsum"):
   rec={};record["methods"][method]=rec
   try:
    rows=np.flatnonzero(np.isfinite(x).all(1) if method=="EAPsum" else np.isfinite(x).any(1));xx=x[rows]
    kwargs=dict(method=method,person_ids=rows.tolist())
    if method in ("EAP","EAPsum"):kwargs["n_quadpts"]=241
    else:kwargs["bounds"]=(-6.,6.)
    z=mirt.fscores(obj,xx,**kwargs);theta=np.asarray(z.theta).ravel();se=np.asarray(z.standard_error).ravel()
    assert list(z.person_ids)==rows.tolist()
    pd.DataFrame(dict(row=rows+1,theta=theta,uncertainty=se)).to_csv(folder/("Python_"+method+".csv"),index=False)
    ref=pd.read_csv(folder/("R_"+method+".csv"));assert np.array_equal(ref.row.to_numpy(),rows+1)
    finite=np.isfinite(theta)&np.isfinite(se)&np.isfinite(ref.theta)&np.isfinite(ref.uncertainty)
    observed=np.isfinite(xx);count=observed.sum(1);raw=np.nansum(xx,1)
    refused=(count==0)|((method=="ML")&((raw==0)|(raw==count)))|(abs(theta)>=6-1e-4)|(abs(ref.theta)>=6-1e-4)
    use=finite&~refused
    td=abs(theta[use]-ref.theta.to_numpy()[use]);sd=abs(se[use]-ref.uncertainty.to_numpy()[use])
    rec.update(executed=True,compared=int(use.sum()),refused_rows=(rows[refused]+1).tolist(),nonfinite_rows=(rows[~finite]+1).tolist(),theta_max=float(td.max()),uncertainty_max=float(sd.max()),theta_pass=bool(np.all(td<=1e-3)),uncertainty_pass=bool(np.all(sd<=1e-5+1e-3*abs(ref.uncertainty.to_numpy()[use]))))
    if method in ("EAP","EAPsum"):
     fine=mirt.fscores(obj,xx,method=method,n_quadpts=481)
     rec["python_quadrature_max"]=float(max(np.max(abs(np.asarray(fine.theta).ravel()-theta)),np.max(abs(np.asarray(fine.standard_error).ravel()-se))))
     rec["quadrature_pass"]=bool(rec["python_quadrature_max"]<=1e-6 and rr["methods"][method]["quadrature_delta"]<=1e-6)
    if method in ("MAP","ML","WLE"):
     from core.irt_binary_methods import modal_diagnostics
     dp=modal_diagnostics(obj,xx[use],theta[use],method);dr=modal_diagnostics(obj,xx[use],ref.theta.to_numpy()[use],method)
     rec["KKT"]={engine:float(np.max(abs(d["projected_score"])))for engine,d in (("Python",dp),("R",dr))}
     rec["objective_max"]=float(np.max(abs(dp["objective"]-dr["objective"])))
     rec["stationarity_pass"]=max(rec["KKT"].values())<=1e-5
     rec["objective_pass"]=rec["objective_max"]<=1e-6
    rec["status"]="MEASURED / GATES PASS" if all(rec[k] for k in rec if k.endswith("_pass")) else "FAIL"
   except Exception as e:rec.update(status="FAIL",error=type(e).__name__+": "+str(e));(folder/("Python_"+method+"_error.txt")).write_text(traceback.format_exc())
 report["elapsed_seconds"]=time.perf_counter()-started
 report["status"]="MEASURED_NOT_CERTIFIED"
 (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
 print("BINARY_METHOD_REPORT="+json.dumps(report))
 archive={str(p.relative_to(out)):p.read_text()for p in out.rglob("*")if p.is_file()and p.suffix in(".json",".csv",".txt")and p.name!="calibration_data.csv"}
 print("BINARY_METHOD_ARCHIVE="+json.dumps(archive))
if __name__=="__main__":run(sys.argv[1],sys.argv[2]if len(sys.argv)>2 else None)
