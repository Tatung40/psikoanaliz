"""Offline comparison after persistent raw upload. No R or fits."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);old=json.loads(Path("validation/global_output_batch4/EVIDENCE.json").read_text())
def read(p):return json.loads(p.read_text())
report=dict(protocol_commit="c9ff78b1de7f896da631ccb2d34d9fda3859a291",new_item_calibrations=0,Monte_Carlo=0,binary={},MIRT={},prior={})
try:
 a=read(root/"PRIOR_AUDIT.json");errs=[];wrong=[];gerrs=[]
 for row in a["rows"]:
  h,n=row["correct_Hessian"],row["numeric_Hessian"];g,gn=row["correct_gradient"],row["numeric_gradient"]
  errs.append(abs(h-n)/(1e-6+1e-7*abs(n)));gerrs.append(abs(g-gn)/(1e-6+1e-7*abs(gn)))
  wrong.append(abs(row["upstream_Hessian"]-n));assert abs(row["upstream_gradient"]-gn)<=1e-6+1e-7*abs(gn)
 report["prior"]=dict(passed=max(errs)<=1 and max(gerrs)<=1 and abs(a["normal_numeric"]+.25)<=1e-6,upstream_defect_confirmed=max(wrong)>1e-3,max_Hessian_scaled_error=max(errs),max_gradient_scaled_error=max(gerrs),upstream_max_error=max(wrong),raw=a)
except Exception as e:report["prior"]=dict(passed=False,error=type(e).__name__+": "+str(e))
for case in("1PL_common","2PL"):
 try:
  r=read(root/case/"R_INFORMATION.json");assert r["passed_preflight"],r
  p=old["models"][case]["Python"];P=np.asarray(p["covariance"]);R=np.asarray(r["covariance"]);rs=np.sqrt(np.diag(R));ps=np.sqrt(np.diag(P))
  center=float(np.max(abs(np.asarray(r["center"])-p["center"])));prob=float(np.max(abs(np.asarray(r["probability"]).transpose(1,0,2)[:,:,1]-p["probability"])))
  covariance=float(np.max(abs(P-R)/(rs[:,None]*rs[None,:])));se=float(np.max(abs(ps-rs)))
  gates=dict(prior_audit=report["prior"]["passed"],center=center<=1e-12,probability=prob<=1e-10,Jacobian=r["Jacobian_gap"]<=1e-8,score=r["score_per_person"]<=1e-5,condition=r["condition"]<=1e8,SE=bool(np.all(abs(ps-rs)<=1e-5+.001*rs)),covariance=covariance<=.001)
  report["binary"][case]=dict(passed=all(gates.values()),gates=gates,SE_max=se,standardized_covariance_max=covariance,center_max=center,probability_max=prob,R=r,native_cached=p)
 except Exception as e:report["binary"][case]=dict(passed=False,error=type(e).__name__+": "+str(e))
try:
 p=read(root/"MRasch2D/Python.json");r=read(root/"MRasch2D/R_INFORMATION.json")
 if not p["preflight"]:
  report["MIRT"]=dict(passed=False,decision="NEW CALIBRATION REQUIRED / SKIPPED",Python=p,R=r)
 else:
  assert r["passed_preflight"],r
  P=np.asarray(p["covariance"]);R=np.asarray(r["covariance"]);rs=np.sqrt(np.diag(R));ps=np.sqrt(np.diag(P));center=float(np.max(abs(np.asarray(p["center"])-r["center"])))
  rp=np.asarray(r["probability"]).transpose(1,0,2);pp=np.asarray(p["probability"]);rp=rp[:,:,1]if pp.ndim==2 else rp
  probability=float(np.max(abs(rp-pp)));cov=float(np.max(abs(P-R)/(rs[:,None]*rs[None,:])));se=float(np.max(abs(ps-rs)))
  gates=dict(center=center<=1e-12,probability=probability<=1e-10,score=max(p["score_per_person"],r["score_per_person"])<=1e-5,condition=max(p["condition"],r["condition"])<=1e8,Jacobian=r["Jacobian_gap"]<=1e-8,SE=bool(np.all(abs(ps-rs)<=1e-5+.001*rs)),covariance=cov<=.001)
  report["MIRT"]=dict(passed=all(gates.values()),gates=gates,SE_max=se,standardized_covariance_max=cov,probability_max=probability,full_coordinates=16,latent_nuisance="rho12",Python=p,R=r)
except Exception as e:report["MIRT"]=dict(passed=False,error=type(e).__name__+": "+str(e))
try:
 p=read(root/"M2PL2D/Python.json");r=read(root/"M2PL2D/R_INFORMATION.json")
 if not p["preflight"]:
  report["MIRT_M2PL"]=dict(passed=False,decision="NEW CALIBRATION REQUIRED / SKIPPED",Python=p,R=r)
 else:
  assert r["passed_preflight"],r
  P=np.asarray(p["covariance"]);R=np.asarray(r["covariance"]);rs=np.sqrt(np.diag(R));ps=np.sqrt(np.diag(P));center=float(np.max(abs(np.asarray(p["center"])-r["center"])))
  rp=np.asarray(r["probability"]).transpose(1,0,2);pp=np.asarray(p["probability"]);rp=rp[:,:,1]if pp.ndim==2 else rp
  probability=float(np.max(abs(rp-pp)));cov=float(np.max(abs(P-R)/(rs[:,None]*rs[None,:])));se=float(np.max(abs(ps-rs)))
  gates=dict(center=center<=1e-12,probability=probability<=1e-10,score=max(p["score_per_person"],r["score_per_person"])<=1e-5,condition=max(p["condition"],r["condition"])<=1e8,Jacobian=r["Jacobian_gap"]<=1e-8,SE=bool(np.all(abs(ps-rs)<=1e-5+.001*rs)),covariance=cov<=.001)
  report["MIRT_M2PL"]=dict(passed=all(gates.values()),gates=gates,SE_max=se,standardized_covariance_max=cov,probability_max=probability,full_coordinates=31,latent_nuisance="rho12",Python=p,R=r)
except Exception as e:report["MIRT_M2PL"]=dict(passed=False,error=type(e).__name__+": "+str(e))
report["passed_binary"]=all(c["passed"]for c in report["binary"].values())
(root/"SUMMARY.json").write_text(json.dumps(report,indent=2,allow_nan=False))
print("B5_SUMMARY="+json.dumps(report,allow_nan=False))
