"""Prospective cached-point RSM scoring comparison; zero item calibration."""
import hashlib,json,subprocess,time,traceback,sys
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd,mirt
from mirt.models import RatingScaleModel
from core import irt_rsm as R
ROOT=Path(__file__).resolve().parents[2]
def dump(p,x):
 Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+"\n")
def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);began=time.perf_counter()
 src=json.loads((ROOT/"validation/rsm_se/EVIDENCE.json").read_text())
 for name in ("data.csv","point.json"):
  raw=src["files"][name].encode();assert hashlib.sha256(raw).hexdigest()==src["sha256"][name]
  (out/name).write_bytes(raw)
 data=pd.read_csv(out/"data.csv");cfg=json.loads((out/"point.json").read_text())
 steps=R.rsm_steps(cfg["delta"],cfg["tau"]);sigma=cfg["sigma"];k=len(steps);C=steps.shape[1]+1
 x=data.iloc[:32].to_numpy(float);partial=x[:4].copy()
 for i in range(4):partial[i,i::3]=np.nan
 x=np.vstack((x,np.zeros((1,k)),np.full((1,k),C-1),partial,np.full((1,k),np.nan)))
 pd.DataFrame(x,columns=data.columns).to_csv(out/"responses.csv",index=False)
 obj=RatingScaleModel(n_items=k,n_categories=C)
 obj.set_parameters(**R.to_mirt_parameterization(cfg["delta"],cfg["tau"]));obj._is_fitted=True
 grid=np.array([-2.,0.,2.])
 probs=np.asarray(obj.probabilities(grid[:,None]))
 expected=np.exp(R.category_log_probs(grid,steps))
 assert np.max(abs(probs-expected))<=1e-10,("native RSM parameter mapping",probs.shape,expected.shape)
 keep=np.flatnonzero(np.isfinite(x).any(1))
 kwargs=dict(prior_mean=np.array([0.]),prior_cov=np.array([[sigma**2]]))
 scores={}
 for method in ("MAP","ML","EAPsum"):
  rows=keep if method!="EAPsum" else np.flatnonzero(np.isfinite(x).all(1))
  opts=dict(n_quadpts=241) if method=="EAPsum" else dict(bounds=(-10.,10.))
  ans=mirt.fscores(obj,x[rows],method=method,person_ids=rows.tolist(),**kwargs,**opts)
  assert list(ans.person_ids)==rows.tolist()
  t=np.asarray(ans.theta).ravel();se=np.asarray(ans.standard_error).ravel()
  qdelta=0.
  if method=="EAPsum":
   fine=mirt.fscores(obj,x[rows],method=method,n_quadpts=481,**kwargs)
   qdelta=float(max(np.max(abs(t-np.asarray(fine.theta).ravel())),np.max(abs(se-np.asarray(fine.standard_error).ravel()))))
  rec=pd.DataFrame(dict(row=rows+1,theta=t,uncertainty=se))
  rec.to_csv(out/("Python_"+method+".csv"),index=False,float_format="%.17g")
  scores[method]=(rec,qdelta)
 with (out/"R_stdout.log").open("w")as so,(out/"R_stderr.log").open("w")as er:
  status=subprocess.run(["Rscript",str(Path(__file__).with_name("rsm_reference.R")),str(out)],stdout=so,stderr=er,timeout=240)
 assert status.returncode==0,(out/"R_stderr.log").read_text()[-2000:]
 reference=json.loads((out/"R_report.json").read_text());report=dict(methods={},N=len(data),J=k,C=C,rows=len(x),sigma=sigma,calibrations=0,Monte_Carlo=0,versions={p:version(p)for p in("mirt","numpy","scipy","pandas")},R=reference,protocol_commit="2002136997f9869dce452f10653b450fad4607bc")
 def objective(xx,t,method):
  ll=np.asarray(obj.log_likelihood(xx,np.asarray(t)[:,None]),float)
  return ll-.5*np.asarray(t)**2/sigma**2 if method=="MAP" else ll
 for method,(pp,qd)in scores.items():
  rr=pd.read_csv(out/("R_"+method+".csv"));assert np.array_equal(pp.row,rr.row)
  rows=pp.row.to_numpy(int)-1;t=pp.theta.to_numpy();se=pp.uncertainty.to_numpy();rt=rr.theta.to_numpy();rs=rr.uncertainty.to_numpy()
  extreme=np.zeros(len(rows),bool)
  if method=="ML":
   total=np.nansum(x[rows],1);extreme=(total==0)|(total==(C-1)*np.isfinite(x[rows]).sum(1))
  finite=np.isfinite(t)&np.isfinite(se)&np.isfinite(rt)&np.isfinite(rs)
  boundary=(abs(t)>=10-1e-4)|(abs(rt)>=10-1e-4)
  use=~extreme&~boundary&finite
  unexpected=~finite&~extreme&~boundary
  td=float(max(abs(t[use]-rt[use])))if use.any()else None
  sd=float(max(abs(se[use]-rs[use])))if use.any()else None
  gradients=[];derivatives=[]
  if method!="EAPsum":
   for estimates in(t[use],rt[use]):
    xx=x[rows[use]];g=[]
    for hs in(1e-4,5e-5):g.append((objective(xx,estimates+hs,method)-objective(xx,estimates-hs,method))/(2*hs))
    gradients.append(float(max(abs(g[-1]))));derivatives.append(float(max(abs(g[0]-g[1]))))
  checks=dict(theta=bool(use.any()and not unexpected.any()and td<=.001),uncertainty=bool(use.any()and np.all(abs(se[use]-rs[use])<=1e-5+.001*abs(rs[use]))),KKT=bool(not gradients or max(gradients)<=1e-5),derivative=bool(not derivatives or max(derivatives)<=1e-6),quadrature=bool(qd<=1e-6 and reference["EAPsum_quadrature_delta"]<=1e-6))
  report["methods"][method]=dict(checks=checks,passed=all(checks.values()),compared=int(use.sum()),theta_max=td,uncertainty_max=sd,unexpected_rows=(rows[unexpected]+1).tolist(),extreme_rows=(rows[extreme]+1).tolist(),boundary_rows=(rows[boundary]+1).tolist(),Python_R_KKT=gradients,derivative_differences=derivatives,Python_quadrature_delta=qd)
 rp=np.asarray(reference["probability"]);report["probability_max"]=float(np.max(abs(rp-expected.transpose(1,0,2))))
 report["passed"]=bool(all(v["passed"]for v in report["methods"].values())and report["probability_max"]<=1e-10 and reference["parameter_drift"]<=1e-12)
 report["seconds"]=time.perf_counter()-began;dump(out/"REPORT.json",report)
 files={p.name:p.read_text()for p in out.iterdir()if p.is_file()and p.suffix in(".json",".csv",".log")}
 dump(out/"EVIDENCE.json",dict(report=report,files=files,sha256={n:hashlib.sha256(v.encode()).hexdigest()for n,v in files.items()}))
 print("B2_RSM_REPORT="+json.dumps(report,allow_nan=False))
 return 0 if report["passed"]else 1
if __name__=="__main__":
 try:raise SystemExit(run(sys.argv[1]))
 except Exception:
  Path(sys.argv[1]).mkdir(exist_ok=True,parents=True);Path(sys.argv[1],"FAILURE.txt").write_text(traceback.format_exc());raise
