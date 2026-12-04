"""One prospective EFA fixed-coefficient R comparison; aggregate publication only."""
import hashlib,json,subprocess,tempfile,time,traceback,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from mirt.results.fit_result import FitResult
from core.irt_mirt_scoring import scoring_fit
from validation.mirt_cfa_phase2.runner import reference_parameter_payload
from validation.global_output_batch2.mirt_wle_kernel import objective
from validation.global_output_batch2.mirt_wle_compare import audit
ROOT=Path(__file__).resolve().parents[2]
def run():
 started=time.perf_counter()
 frozen=json.loads((ROOT/"validation/mirt_numerical_closure/MICRO_EVIDENCE.json").read_text())
 old=json.loads((ROOT/"validation/global_output_batch2/WLE_FAILED_REFERENCE.json").read_text())
 name="EFA_fixed"
 report=dict(protocol_commit="d19af545657f0b713dc27d12dc50df9a523f2c80",scope="EFA_fixed original32 diagnostic patterns only",item_calibrations=0,Monte_Carlo=0,Python_optimizations=0,R_reference_attempts=1,passed=False)
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp);d=root/name;d.mkdir()
  wanted=("settings.json","Python/fit.json","evaluate_saved/parameters.csv","evaluate_saved/metadata.json","data.csv","ids.csv")
  for rel in wanted:
   key=name+"/"+rel;text=frozen["files"][key]
   assert hashlib.sha256(text.encode()).hexdigest()==frozen["sha256"][key]
   p=d/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
  cache=old["files"][name+"/Python.json"]
  assert hashlib.sha256(cache.encode()).hexdigest()==old["sha256"][name+"/Python.json"]
  records=json.loads(cache)
  native=FitResult.from_dict(json.loads((d/"Python/fit.json").read_text()))
  pars=pd.read_csv(d/"evaluate_saved/parameters.csv");meta=json.loads((d/"evaluate_saved/metadata.json").read_text())
  payload=native.to_dict(include_standard_errors=False)
  payload["parameters"]=reference_parameter_payload("GPCM",pars[["a1","a2"]],pars.filter(regex="^d"))
  payload["latent_covariance"]=meta["covariance"]
  sf=scoring_fit(FitResult.from_dict(payload))
  a=np.asarray(sf.model.parameters["discrimination"]);b=np.asarray(sf.model.parameters["steps"])
  x=pd.read_csv(d/"data.csv").to_numpy();assert len(x)==32 and len(records)==32
  grid=np.array([(u,v)for v in(-2,0,2)for u in(-2,0,2)],float)
  lp=np.concatenate((np.zeros((9,len(a),1)),np.cumsum((grid@a.T)[:,:,None]-a.sum(1)[None,:,None]*b[None,:,:],axis=2)),axis=2)
  prob=np.exp(lp-logsumexp(lp,axis=2,keepdims=True))
  assert np.max(abs(prob-sf.model.probability(grid)))<=1e-12
  cat=np.arange(prob.shape[2]);mu=prob@cat;var=(prob*cat**2).sum(2)-mu**2
  info=var[:,:,None,None]*np.einsum("ir,is->irs",a,a)[None,:,:,:]
  (d/"expected.json").write_text(json.dumps(dict(probability=prob.transpose(1,0,2).tolist(),information=info.transpose(1,0,2,3).tolist())))
  audits=audit(np.array([.23,-.41]),x[0],a,b)
  assert all(c["score_error"]<=1e-5 and c["Hessian_error"]<=1e-4 for c in audits)
  # Verify the archived Python point/covariance belongs to this exact objective.
  ptheta=np.array([v["theta"]for v in records]);pcov=np.array([v["covariance"]for v in records])
  pkkt=[];pv=[]
  for row,t,cv in zip(x,ptheta,pcov):
   v,g,H=objective(t,row,a,b);pkkt.append(float(max(abs(t-np.clip(t-g,-6,6)))));pv.append(v)
   np.testing.assert_allclose(cv,np.linalg.inv(H),rtol=0,atol=1e-10)
  reference=subprocess.run(["Rscript",str(Path(__file__).with_name("efa_wle_reference.R")),str(root)],capture_output=True,text=True,timeout=240)
  if reference.returncode:
   report.update(failure="R fixed-estimate reference failed",R_exit=reference.returncode,diagnostic=reference.stderr[-1600:])
   return report
  pre=json.loads((d/"preflight.json").read_text());rr=pd.read_csv(d/"R_scores.csv");rd=json.loads((d/"R_report.json").read_text())
  rc=pd.read_csv(d/"R_covariance.csv").Value.to_numpy().reshape(32,2,2)
  rt=rr[["F1","F2"]].to_numpy();rs=rr[["SE_F1","SE_F2"]].to_numpy()
  from validation.global_output_batch3.convergence_codes import parse_codes
  codes=np.asarray([np.nan if n is None else n for n in parse_codes(rd["convergence_codes"])],float);rg=[];rv=[];rhgood=[]
  for row,t in zip(x,rt):
   try:
    v,g,H=objective(t,row,a,b);rg.append(float(max(abs(t-np.clip(t-g,-6,6)))));rv.append(v)
    eigen=np.linalg.eigvalsh(H);rhgood.append(bool(eigen[0]>0 and eigen[-1]/eigen[0]<=1e8))
   except (ValueError,np.linalg.LinAlgError):
    rg.append(float("inf"));rv.append(float("nan"));rhgood.append(False)
  finite=np.isfinite(rt).all(1)&np.isfinite(rs).all(1)&np.isfinite(rc).all(axis=(1,2))
  def mx(z):
   z=np.asarray(z);return float(np.max(abs(z)))if np.isfinite(z).all()else None
  td=mx(ptheta-rt);sd=mx(np.sqrt(np.diagonal(pcov,axis1=1,axis2=2))-rs)
  cd=mx((pcov-rc)/(rs[:,:,None]*rs[:,None,:]));vd=mx(np.array(pv)-rv)
  goodR=finite&np.isin(codes,[1,2])&(np.array(rg)<=1e-5)&np.array(rhgood)&(np.max(abs(rt),axis=1)<6-1e-4)
  gates=dict(preflight=pre["nonexploratory"]and pre["probability_max"]<=1e-10 and pre["information_max"]<=1e-8,
   parameter_drift=rd["parameter_drift"]<=1e-12,all_rows=bool(finite.all()),
   R_convergence_KKT=bool(goodR.all()),Python_convergence_KKT=bool(all(v["valid"]for v in records)and max(pkkt)<=1e-5),
   theta=td is not None and td<=1e-3,covariance=cd is not None and cd<=1e-3,
   uncertainty=bool(finite.all()and np.all(abs(np.sqrt(np.diagonal(pcov,axis1=1,axis2=2))-rs)<=1e-5+.001*abs(rs))),
   objective=vd is not None and vd<=1e-8)
  report.update(passed=all(gates.values()),gates=gates,preflight=pre,rows=32,theta_max=td,uncertainty_max=sd,
   standardized_covariance_max=cd,objective_max=vd,Python_KKT_max=mx(pkkt),R_KKT_max=mx(rg),
   Python_refusals=sum(not v["valid"]for v in records),R_refusals=int((~goodR).sum()),
   R_code_counts={str(k):int(np.count_nonzero(codes==k))for k in np.unique(codes[np.isfinite(codes)])},
   R_nonfinite_codes=int(np.count_nonzero(~np.isfinite(codes))),derivative_audit=audits,
   versions=dict(R=rd["R"],R_mirt=rd["mirt"]),parameter_drift=rd["parameter_drift"],elapsed_seconds=time.perf_counter()-started,
   publication="Aggregate only. No response/person-level values retained or uploaded.",M255="NOT RERUN; historical three code3 refusals remain")
 return report
if __name__=="__main__":
 try:result=run()
 except Exception as exc:result=dict(passed=False,failure=type(exc).__name__,diagnostic=str(exc)[:1600],item_calibrations=0,Monte_Carlo=0)
 Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
 print("B3_EFA_AGGREGATE="+json.dumps(result,allow_nan=False))
 # Failed scientific gates are evidence, not a reason to repeat this bounded attempt.
