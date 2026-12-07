
"""Aggregate-only new root-solver comparison, no optimization or scoring."""
import json,numpy as np,pandas as pd
from pathlib import Path
from validation.global_output_batch2.mirt_wle_kernel import objective
root=Path("validation-output/master/port_wle");rep={"cases":{},"new_calibrations":0,"new_Python_scoring":64,"Monte_Carlo":0}
for name in ("EFA_R_fixed_complete","M255_native_partial","EFA_native_complete","EFA_native_partial"):
 d=root/name
 try:
  py=json.loads((d/"Python.json").read_text());rr=json.loads((d/"R_ROOTS_RAW.json").read_text());cfg=json.loads((d/"R_CONFIG.json").read_text())
  pars=pd.read_csv(d/"evaluate_saved/parameters.csv");meta=json.loads((d/"evaluate_saved/metadata.json").read_text());a=pars[["a1","a2"]].to_numpy();inc=pars.filter(regex="^d").to_numpy()
  b=-inc/a.sum(1)[:,None];x=pd.read_csv(d/"responses.csv").to_numpy();grid=np.array([[u,v]for v in (-2,0,2)for u in (-2,0,2)])
  from scipy.special import softmax
  expected=[]
  for ai,bi in zip(a,b):
   eta=np.column_stack((np.zeros(len(grid)),np.cumsum((grid@ai)[:,None]-ai.sum()*bi,axis=1)));expected.append(softmax(eta,axis=1))
  prob=float(np.max(abs(np.asarray(expected)-np.asarray(json.loads((d/"R_probability.json").read_text())))))
  diffs=[];refusals=0;codes={};rK=0.;pK=0.
  assert len(py)==len(rr)==len(x)==32
  for p,r,y in zip(py,rr,x):
   if "error" in r:refusals+=1;continue
   t=np.asarray(r["theta"]);H=np.asarray(r["Hessian"]);ev=np.linalg.eigvalsh(H)
   val,g,hh=objective(t,y,a,b);k=float(max(abs(t-np.clip(t-g,-6,6))));rK=max(rK,k);pK=max(pK,p["KKT"])
   code=str(r["code"]);codes[code]=codes.get(code,0)+1
   valid=p["valid"]and r["code"]==0 and r["independent_gradient_error"]<=1e-6 and r["independent_Hessian_error"]<=1e-6 and k<=1e-5 and max(abs(t))<6-1e-4 and min(ev)>0 and max(ev)/min(ev)<=1e8
   if not valid:refusals+=1;continue
   cov=np.linalg.inv(H);rs=np.sqrt(np.diag(cov));pc=np.asarray(p["covariance"]);ps=np.sqrt(np.diag(pc))
   diffs.append(dict(theta=float(max(abs(t-np.asarray(p["theta"])))),SD=float(max(abs(rs-ps))),cov=float(np.max(abs((cov-pc)/(rs[:,None]*rs[None,:])))),objective=abs(p["objective"]-r["objective"]),identity=abs(val-r["objective"]),SE_gate=bool(np.all(abs(rs-ps)<=1e-5+.001*abs(rs)))))
  maximum=lambda key:max([z[key]for z in diffs],default=None)
  gates=dict(all_rows=refusals==0 and len(diffs)==32,probability=prob<=1e-10,coordinates=bool(cfg["nonexploratory"]and cfg["drift"]<=1e-12 and np.max(abs(np.asarray(cfg["latent_covariance"])-np.asarray(meta["covariance"])))<=1e-12),theta=maximum("theta")is not None and maximum("theta")<=.001,covariance=maximum("cov")is not None and maximum("cov")<=.001,objective=maximum("objective")is not None and maximum("objective")<=1e-8 and maximum("identity")<=1e-8,uncertainty=bool(diffs)and all(z["SE_gate"]for z in diffs))
  rep["cases"][name]=dict(passed=all(gates.values()),gates=gates,rows=32,refusals=refusals,R_code_counts=codes,theta_max=maximum("theta"),SD_max=maximum("SD"),standardized_covariance_max=maximum("cov"),objective_max=maximum("objective"),probability_max=prob,R_KKT_max=rK,Python_KKT_max=pK,timing=json.loads((d/"TIMING.json").read_text()))
 except Exception as ex:rep["cases"][name]=dict(passed=False,error=repr(ex))
rep["passed"]=all(z["passed"]for z in rep["cases"].values())
(root/"AGGREGATE.json").write_text(json.dumps(rep,indent=2,allow_nan=False))
print("MASTER_PORT_WLE_AGGREGATE="+json.dumps(rep,allow_nan=False))
