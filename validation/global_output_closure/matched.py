"""Cached-only matched-definition recovery. No scoring API or R execution."""
import io,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from mirt.models import GradedResponseModel,PartialCreditModel,GeneralizedPartialCredit,NominalResponseModel
from core.irt_binary_methods import modal_diagnostics,_objective
ROOT=Path(__file__).resolve().parents[2]
def run(out,reference=None):
 start=time.perf_counter();root=Path(__file__).parent
 archive=json.loads((root/"ORIGINAL_EVIDENCE.json").read_text());files=archive["files"]
 result=dict(reference_run=46995497793,source_recovery_run=46997057373,R_reexecutions=0,item_calibrations=0,Monte_Carlo=0,models={})
 classes=dict(GRM=GradedResponseModel,PCM=PartialCreditModel,GPCM=GeneralizedPartialCredit,NRM=NominalResponseModel)
 for model,cls in classes.items():
  params={k:np.array(v,float)for k,v in json.loads(files[model+"/parameters.json"]).items()}
  x=pd.read_csv(io.StringIO(files[model+"/responses.csv"])).to_numpy(float)
  obj=cls(n_items=x.shape[1],n_categories=4)
  if model=="PCM":assert np.array_equal(params.pop("discrimination"),np.ones(x.shape[1]))
  obj.set_parameters(**params);obj._is_fitted=True
  methods={};result["models"][model]=methods
  for method in ("MAP","ML","WLE"):
   raw=pd.read_csv(io.StringIO(files[model+"/Python_"+method+".csv"]))
   ref=pd.read_csv(io.StringIO(files[model+"/R_"+method+".csv"]))
   assert np.array_equal(raw.row,ref.row);rows=raw.row.to_numpy(int)-1;xx=x[rows]
   if reference and method in ("ML","WLE"):
    rp=Path(reference)/model/("R_expected_"+method+".csv");expected=pd.read_csv(rp)
    assert np.array_equal(expected.row,ref.row)
    ref["uncertainty"]=expected.uncertainty
    files[model+"/R_expected_"+method+".csv"]=rp.read_text()
   t=raw.theta.to_numpy().copy();se=raw.uncertainty.to_numpy().copy();before=t.copy()
   refined=[];audit=[]
   if model=="GPCM" and method=="MAP":
    native=modal_diagnostics(obj,xx,t,method)
    for n in np.flatnonzero(abs(native["projected_score"])>1e-5):
     original=float(t[n]);v0=-float(_objective(obj,xx[n:n+1],np.array([t[n]]),method)[0])
     for _ in range(3):
      g=-float(modal_diagnostics(obj,xx[n:n+1],np.array([t[n]]),method)["score"][0])
      info=sum(float(np.asarray(obj.information(np.array([[t[n]]]),item_idx=j)).ravel()[0]) for j in range(xx.shape[1]) if np.isfinite(xx[n,j]))
      h=1+info
      if abs(g)<=1e-8:break
      if not np.isfinite(h) or h<=0:break
      candidate=float(np.clip(t[n]-g/h,-6,6))
      value=-float(_objective(obj,xx[n:n+1],np.array([candidate]),method)[0])
      if value>v0+32*np.finfo(float).eps*max(1,abs(v0)):break
      t[n]=candidate;v0=value
     info=sum(float(np.asarray(obj.information(np.array([[t[n]]]),item_idx=j)).ravel()[0]) for j in range(xx.shape[1]) if np.isfinite(xx[n,j]))
     se[n]=1/np.sqrt(1+info);refined.append(int(rows[n]+1))
     # Independent categorical posterior derivative, not the numerical Newton score.
     analytic=float(t[n]);hessian=1.
     for j,code in enumerate(xx[n]):
      if not np.isfinite(code):continue
      p=np.asarray(obj.probability(np.array([[t[n]]]),item_idx=j)).ravel();k=np.arange(len(p));mean=float(p@k);a=float(params["discrimination"][j])
      analytic+=a*(mean-code);hessian+=a*a*float(p@((k-mean)**2))
     numerical=-float(modal_diagnostics(obj,xx[n:n+1],np.array([t[n]]),method)["score"][0])
     hstep=1e-4
     f=lambda z:-float(_objective(obj,xx[n:n+1],np.array([z]),method)[0])
     hn=(f(t[n]+hstep)-2*f(t[n])+f(t[n]-hstep))/hstep**2
     audit.append(dict(row=int(rows[n]+1),analytic_score=analytic,numerical_score=numerical,score_error=abs(analytic-numerical),hessian=hessian,numerical_hessian=hn,hessian_relative_error=abs(hn-hessian)/hessian))
   if method in ("ML","WLE"):
    tt=np.where(np.isfinite(t),t,0.)[:,None];information=np.zeros(len(t))
    for j in range(xx.shape[1]):information+=np.asarray(obj.information(tt,item_idx=j)).ravel()*np.isfinite(xx[:,j])
    with np.errstate(divide="ignore",invalid="ignore"):se=1/np.sqrt(information)
   diag=modal_diagnostics(obj,xx,np.where(np.isfinite(t),t,0.),method)
   rd=modal_diagnostics(obj,xx,np.where(np.isfinite(ref.theta),ref.theta,0.),method)
   extreme=np.zeros(len(rows),bool)
   if method=="ML" and model!="NRM":
    total=np.nansum(xx,1);extreme=(total==0)|(total==3*np.isfinite(xx).sum(1))
   boundary=(abs(t)>=6-1e-4)|(abs(ref.theta.to_numpy())>=6-1e-4)
   finite=np.isfinite(t)&np.isfinite(se)&np.isfinite(ref.theta)&np.isfinite(ref.uncertainty)&(se>0)&(ref.uncertainty>0)
   use=finite&~boundary&~extreme;bad=~finite&~boundary&~extreme
   td=abs(t[use]-ref.theta.to_numpy()[use]);sd=abs(se[use]-ref.uncertainty.to_numpy()[use])
   kkt=float(np.max(abs(diag["projected_score"][use])));rkkt=float(np.max(abs(rd["projected_score"][use])))
   step=float(np.max(diag["derivative_step_difference"][use]))
   tp=bool(not bad.any() and np.all(td<=.001) and kkt<=1e-5 and rkkt<=1e-5 and step<=1e-6)
   tp=bool(tp and all(a["score_error"]<=1e-6 and a["hessian_relative_error"]<=1e-4 for a in audit))
   sp=bool(tp and np.all(sd<=1e-5+1e-3*abs(ref.uncertainty.to_numpy()[use])))
   methods[method]=dict(compared=int(use.sum()),theta_max=float(td.max()),uncertainty_max=float(sd.max()),Python_KKT=kkt,R_KKT=rkkt,theta_pass=tp,uncertainty_pass=sp,passed=tp and sp,refused_rows=(rows[boundary|extreme]+1).tolist(),unexplained_rows=(rows[bad]+1).tolist(),refined_rows=refined,derivative_audit=audit,raw_SE_max=float(np.nanmax(abs(raw.uncertainty-ref.uncertainty))))
   files[model+"/Matched_"+method+".csv"]=pd.DataFrame(dict(row=rows+1,raw_theta=before,theta=t,raw_uncertainty=raw.uncertainty,uncertainty=se,KKT=diag["projected_score"])).to_csv(index=False)
 result["R_uncertainty_definition"]="Expected observed-item Fisher SE via actual mirt::testinfo; original fscores response.pattern recursion drops expected.info"
 result["original_unmatched_report"]="ORIGINAL_EVIDENCE.json; original curvature and failed gates unchanged"
 if reference:result["R_expected_api"]=json.loads((Path(reference)/"R_expected_report.json").read_text())
 result["seconds"]=time.perf_counter()-start
 output=Path(out);output.mkdir(parents=True,exist_ok=True)
 archive=dict(report=result,files=files)
 (output/"MATCHED_EVIDENCE.json").write_text(json.dumps(archive,allow_nan=False))
 print("MATCHED_ARCHIVE="+json.dumps(archive,allow_nan=False))
if __name__=="__main__":run(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
