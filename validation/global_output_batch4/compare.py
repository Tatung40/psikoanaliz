"""Offline parse/compare AFTER raw artifact upload. No R, fits, or scoring."""
import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.global_output_batch4.candidates import kernel_eg_see,nominal_g2
from core import equating_kernel as K
root=Path(sys.argv[1]);report=dict(protocol_commit="23301e0b5801ce0d6700226d3125d3c1e8e7cd9e",new_item_calibrations=0,Monte_Carlo=0,models={},kernel={},nominal={})
def read(p):return json.loads(p.read_text())
for case in ("1PL_fixed","1PL_common","2PL"):
 try:
  py=read(root/case/"Python_covariance.json");r=read(root/case/"R_covariance.json");assert py["passed"]and r["passed"],(py.get("error"),r.get("error"))
  P=np.asarray(py["covariance"]);R=np.asarray(r["covariance"]);rs=np.sqrt(np.diag(R));ps=np.sqrt(np.diag(P))
  center=float(np.max(abs(np.asarray(r["center"])-py["center"])));prob=float(np.max(abs(np.asarray(r["probability"]).transpose(1,0,2)[:,:,1]-py["probability"])))
  cov=float(np.max(abs(P-R)/(rs[:,None]*rs[None,:])));se=float(np.max(abs(ps-rs)))
  gates=dict(center=center<=1e-12,probability=prob<=1e-10,covariance=cov<=.001,SE=bool(np.all(abs(ps-rs)<=1e-5+.001*rs)))
  report["models"][case]=dict(passed=all(gates.values()),gates=gates,center=center,probability=prob,SE_max=se,standardized_covariance_max=cov,score_per_person=py["score_per_person"],condition=py["condition"],R=r,Python=py)
 except Exception as ex:report["models"][case]=dict(passed=False,error=type(ex).__name__+": "+str(ex)[:1200])
for kernel in K.KERNELS:
 try:
  r=read(root/("kernel_"+kernel+".json"));assert r["passed"],r
  fx=np.asarray(r["frequencyX"]);fy=np.asarray(r["frequencyY"]);ref=np.asarray(r["SEE"]);eqR=dict(eqYx=np.asarray(r["equating"]["eqYx"]),h=r["h"])
  same=kernel_eg_see(fx,fy,kernel=kernel,equating=eqR)
  eq=K.kernel_equate("EG",kernel=kernel,r=fx/fx.sum(),s=fy/fy.sum(),N=fx.sum(),M=fy.sum());see=kernel_eg_see(fx,fy,kernel=kernel,equating=eq)
  ds=float(np.max(abs(same-ref)));delta=float(np.max(abs(see-ref)));point=float(np.max(abs(eq["eqYx"]-eqR["eqYx"])));band=max(abs(eq["h"][key]-float(np.asarray(r["h"][key]).ravel()[0]))for key in ("hx","hy"))
  gates=dict(fixed_SEE=ds<=1e-10,SEE=bool(np.all(abs(see-ref)<=1e-6+1e-5*abs(ref))),point=point<=1e-5,bandwidth=band<=1e-6)
  report["kernel"][kernel]=dict(passed=all(gates.values()),gates=gates,SEE_max=delta,fixed_SEE_max=ds,point_max=point,bandwidth_max=band,R=r,Python_SEE=see.tolist())
 except Exception as ex:report["kernel"][kernel]=dict(passed=False,error=type(ex).__name__+": "+str(ex)[:1200])
try:
 cfg=read(root/"NRM/input.json");params=cfg["parameters"];masks={k:np.ones(np.asarray(v).shape,bool).tolist()for k,v in params.items()}
 for key in masks:
  a=np.asarray(masks[key]);a[:,0]=False;masks[key]=a.tolist()
 model=FitResult.from_dict(dict(model=dict(name="NRM",n_items=8,n_factors=1,item_names=list(pd.read_csv(root/"NRM/data.csv").columns),n_categories=[4]*8,free_parameter_masks=masks),parameters=params,log_likelihood=0,aic=0,bic=0,n_parameters=48,n_observations=300,converged=False,n_iterations=0)).model
 x=pd.read_csv(root/"NRM/data.csv").to_numpy(float);theta=pd.read_csv(root/"NRM/scores.csv").theta.to_numpy()
 for cond in ("complete","partial"):
  xx=x.copy()
  if cond=="partial":xx[(np.arange(xx.size).reshape(xx.shape)+1)%17==0]=np.nan
  stats,tables=nominal_g2(xx,theta,model.probability);r=read(root/"NRM"/("R_G2_"+cond+".json"));rs=np.asarray(r["table"]["G2"]);delta=float(np.max(abs(stats-rs)))
  perm=np.array([2,0,3,1]);inverse=np.argsort(perm);xp=xx.copy();obs=np.isfinite(xp);xp[obs]=inverse[xp[obs].astype(int)]
  swapped,_=nominal_g2(xp,theta,lambda z:model.probability(z)[:,:,perm])
  pdiff=float(np.max(abs(stats-swapped)))
  report["nominal"][cond]=dict(passed=delta<=1e-8 and pdiff<=1e-8,statistic_max=delta,permutation_max=pdiff,R=r,Python_G2=stats.tolist(),group_counts=[[z["N"]for z in t]for t in tables])
except Exception as ex:report["nominal"]["error"]=dict(passed=False,error=type(ex).__name__+": "+str(ex)[:1200])
report["passed"]=all(c["passed"]for group in ("models","kernel","nominal")for c in report[group].values())
(root/"SUMMARY.json").write_text(json.dumps(report,indent=2,allow_nan=False))
print("B4_SUMMARY="+json.dumps(report,allow_nan=False))
