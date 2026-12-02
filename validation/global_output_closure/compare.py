"""Prospective fixed-coefficient scoring probe; never calibrates items."""
import base64,hashlib,io,json,subprocess,sys,time,traceback,zlib
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import mirt
from mirt.models import GradedResponseModel,PartialCreditModel,GeneralizedPartialCredit,NominalResponseModel
from core.irt_binary_methods import modal_diagnostics
ROOT=Path(__file__).resolve().parents[2]
CLASSES=dict(GRM=GradedResponseModel,PCM=PartialCreditModel,GPCM=GeneralizedPartialCredit,NRM=NominalResponseModel)
def run(out,cached_reference=None):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
 if cached_reference:
  import shutil
  shutil.copytree(Path(cached_reference),out,dirs_exist_ok=True)
 evidence=ROOT/"validation/evidence/r_polytomous.json"
 cases=json.loads(evidence.read_text())["cases"]
 report=dict(protocol_sha256=hashlib.sha256(Path(__file__).with_name("PROTOCOL.json").read_bytes()).hexdigest(),source_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),versions={p:version(p) for p in ("mirt","numpy","scipy","pandas")},item_calibrations=0,Monte_Carlo=0,models={})
 assert version("mirt")=="1.2.0"
 for c in cases:
  model=c["model"];d=out/model;d.mkdir(exist_ok=True)
  dat=pd.read_csv(io.StringIO(zlib.decompress(base64.b64decode(c["data"]["zlib_base64"])).decode()))
  dat.to_csv(d/"calibration_data.csv",index=False)
  params=c["R_parameters"];(d/"parameters.json").write_text(json.dumps(params))
  x=dat.iloc[:32].to_numpy(float)
  partial=x[:4].copy()
  for i in range(4):partial[i,i::3]=np.nan
  x=np.vstack((x,np.zeros((1,x.shape[1])),np.full((1,x.shape[1]),3),partial,np.full((1,x.shape[1]),np.nan)))
  pd.DataFrame(x,columns=dat.columns).to_csv(d/"responses.csv",index=False)
  report["models"][model]=dict(rows=len(x),methods={})
 if not cached_reference:
  result=subprocess.run(["Rscript",str(Path(__file__).with_name("reference.R")),str(out.resolve())],capture_output=True,text=True,timeout=180)
  (out/"R_stdout.txt").write_text(result.stdout);(out/"R_stderr.txt").write_text(result.stderr)
  if result.returncode:raise RuntimeError("R batch failed; retained stdout/stderr")
 for c in cases:
  model=c["model"];d=out/model;params={k:np.asarray(v,float) for k,v in c["R_parameters"].items()}
  x=pd.read_csv(d/"responses.csv").to_numpy(float);obj=CLASSES[model](n_items=x.shape[1],n_categories=4)
  if model=="PCM":
   assert np.array_equal(params.pop("discrimination"),np.ones(x.shape[1]))
  obj.set_parameters(**params);obj._is_fitted=True
  row=report["models"][model];row["R"]=json.loads((d/"R_report.json").read_text())
  for method in ("MAP","ML","WLE"):
   rec={};row["methods"][method]=rec
   try:
    rr=pd.read_csv(d/("R_"+method+".csv"));rows=rr.row.to_numpy(int)-1;xx=x[rows]
    previous=d/("Python_"+method+".csv")
    if cached_reference and previous.exists():
     old=pd.read_csv(previous);assert np.array_equal(old.row.to_numpy(),rows+1)
     t=old.theta.to_numpy();se=old.uncertainty.to_numpy();rec["scoring_reused"]=True
    else:
     z=mirt.fscores(obj,xx,method=method,bounds=(-6.,6.),person_ids=rows.tolist())
     t=np.asarray(z.theta).ravel();se=np.asarray(z.standard_error).ravel()
     assert list(z.person_ids)==rows.tolist()
     rec["scoring_reused"]=False
    diag=modal_diagnostics(obj,xx,np.where(np.isfinite(t),t,0.),method)
    rd=modal_diagnostics(obj,xx,np.where(np.isfinite(rr.theta.to_numpy()),rr.theta.to_numpy(),0.),method)
    finite=np.isfinite(t)&np.isfinite(se)&np.isfinite(rr.theta)&np.isfinite(rr.uncertainty)
    boundary=(abs(t)>=6-1e-4)|(abs(rr.theta.to_numpy())>=6-1e-4)
    extreme=np.zeros(len(rows),bool)
    if method=="ML" and model!="NRM":
     observed=np.isfinite(xx);raw=np.nansum(xx,axis=1);extreme=(raw==0)|(raw==3*observed.sum(1))
    use=finite&~boundary&~extreme
    unexplained=~finite&~boundary&~extreme
    rec["unexplained_nonfinite_rows"]=(rows[unexplained]+1).tolist()
    rec["extreme_rows"]=(rows[extreme]+1).tolist()
    td=abs(t[use]-rr.theta.to_numpy()[use]);sd=abs(se[use]-rr.uncertainty.to_numpy()[use])
    station=np.max(abs(diag["projected_score"][use])) if use.any() else float("inf")
    numerical=np.max(diag["derivative_step_difference"][use]) if use.any() else float("inf")
    rec.update(compared=int(use.sum()),nonfinite_rows=(rows[~finite]+1).tolist(),boundary_rows=(rows[boundary]+1).tolist(),theta_max=float(td.max()) if len(td) else None,uncertainty_max=float(sd.max()) if len(sd) else None,projected_gradient_max=float(station),derivative_step_difference_max=float(numerical))
    rg=float(np.max(abs(rd["projected_score"][use]))) if use.any() else None
    rec["R_projected_gradient_max"]=rg
    rec["theta_pass"]=bool(use.any() and not unexplained.any() and np.all(td<=.001) and station<=1e-5 and numerical<=1e-6 and rg<=1e-5)
    rec["uncertainty_pass"]=bool(rec["theta_pass"] and np.all(sd<=1e-5+1e-3*abs(rr.uncertainty.to_numpy()[use])))
    rec["passed"]=rec["theta_pass"] and rec["uncertainty_pass"]
    pd.DataFrame(dict(row=rows+1,theta=t,uncertainty=se,objective=diag["objective"],projected_score=diag["projected_score"])).to_csv(d/("Python_"+method+".csv"),index=False)
   except Exception as e:
    rec.update(passed=False,error=type(e).__name__+": "+str(e));(d/(method+"_error.txt")).write_text(traceback.format_exc())
 report["reference_run"]=46995497793
 report["recovery"]="PCM fixed-discrimination API correction; all R CSVs reused; completed GRM Python CSVs reused"
 report["seconds"]=time.perf_counter()-start
 (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
 archive={str(p.relative_to(out)):p.read_text() for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".csv",".txt")}
 archive["report.json"]=json.dumps(report,allow_nan=False)
 (out/"EVIDENCE.json").write_text(json.dumps(dict(report=report,files=archive),allow_nan=False))
 print("GLOBAL_OUTPUT_REPORT="+json.dumps(report,allow_nan=False))
 print("GLOBAL_OUTPUT_ARCHIVE="+(out/"EVIDENCE.json").read_text())
if __name__=="__main__":run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
