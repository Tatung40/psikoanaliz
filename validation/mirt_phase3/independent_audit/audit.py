"""Independent cached Phase 3 audit. Exactly two explicit missing-cache recoveries."""
import argparse,hashlib,json,os,platform,time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize._numdiff import approx_derivative
from scipy.special import logsumexp
from core import irt_multidim_general as E
from validation.mirt_phase3.compare import pack_reference,hessian
from validation.r_mirt_phase1.harness import discrepancies

HERE=Path(__file__).resolve().parent
PHASE=HERE.parent
ROOT=HERE.parents[2]
CRITERIA=ROOT/"validation/mirt_stage1/criteria.json"
EXPECTED_CRITERIA="5b666c899ee9cc53e3683b99fe6d192816fdcc0731ca0a32b61607f612910d44"
FREE_NAMES=("free_c_3PL_2D_within","free_c_3PL_3D_between","free_c_3PL_3D_within","free_4PL_2D_within","free_4PL_3D_between","free_4PL_3D_within")
RECOVERY_NAMES=FREE_NAMES[:2]
C=json.loads(CRITERIA.read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):
 Path(path).parent.mkdir(parents=True,exist_ok=True)
 Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+"\n")
def key(cfg):return (cfg["family"],int(cfg["q"]),bool(cfg.get("within",(np.asarray(cfg["pattern"]).sum(1)>1).any())),bool(cfg["free_c"]),bool(cfg["free_u"]))
def historical():
 records=[]
 records+=json.loads((PHASE/"fixed_3PL_initial_evidence.json").read_text())["cases"]
 for name in ("expansion_evidence.json","free4_precision_evidence.json"):
  records += [c for s in json.loads((PHASE/name).read_text())["stages"] for c in s["cases"]]
 accepted={}
 for r in records:
  if r["status"]!="NUMERICALLY VALIDATED / NOT CERTIFIED":continue
  assert r["Python"]["converged"] and r["R"]["converged"] and r["R"]["constraints_valid"]
  assert r["settings"]["criteria_sha256"]==sha(CRITERIA)==EXPECTED_CRITERIA
  assert all(v["status"]=="PASS" for v in r["comparison"].values())
  accepted[key(r["settings"])]=r
 assert len(accepted)==10
 return accepted
def original_summary():
 return [json.loads((PHASE/"free_closure"/n/"report.json").read_text()) for n in FREE_NAMES]
def physics(cfg):
 # A saved valid physical point can be evaluated without enabling its unsupported optimizer boxes.
 s=E.Specification(np.asarray(cfg["pattern"]),cfg["family"],True,cfg["free_c"],cfg["free_u"],c=cfg["c"],u=cfg["u"])
 try:
  E.Specification(np.asarray(cfg["pattern"]),cfg["family"],True,cfg["free_c"],cfg["free_u"],c=cfg["c"],u=cfg["u"],c_bounds=tuple(cfg["c_bounds"]),u_bounds=tuple(cfg["u_bounds"]))
  support=True
 except ValueError:support=False
 return s,support
def reference_arrays(folder,cfg):
 q=cfg["q"];j=cfg["J"]
 p=pd.read_csv(folder/"probabilities.csv").sort_values(["Node","Item"]).Probability.to_numpy().reshape(-1,j)
 info=pd.read_csv(folder/"information.csv").sort_values(["Node","Item","Row","Column"]).Information.to_numpy().reshape(-1,j,q,q)
 grid=pd.read_csv(folder/"integration_probabilities.csv").sort_values(["Node","Item"]).Probability.to_numpy().reshape(-1,j)
 w=pd.read_csv(folder/"prior.csv").weight.to_numpy()
 return p,info,grid,w
def posterior(data,p,w,nodes):
 # Selection avoids 0*(-inf); impossible node/response combinations get zero posterior mass. No clipping/imputation.
 with np.errstate(divide="ignore"):
  lp=np.log(p);lq=np.log1p(-p);ell=np.broadcast_to(np.log(w),(len(data),len(w))).copy()
 for j in range(data.shape[1]):ell+=np.where(data[:,j,None]==1,lp[None,:,j],lq[None,:,j])
 norm=logsumexp(ell,axis=1);post=np.exp(ell-norm[:,None]);mu=post@nodes
 delta=nodes[None,:,:]-mu[:,None,:]
 cov=np.einsum("nk,nkr,nks->nrs",post,delta,delta,optimize=True)
 return float(norm.sum()),mu,cov
def names(s):
 return [f"a[{i+1},{d+1}]" for i,d in zip(*np.where(s.pattern))]+[f"delta[{i+1}]" for i in range(s.j)]+([f"c[{i+1}]" for i in range(s.j)] if s.free_c else [])+([f"u[{i+1}]" for i in range(s.j)] if s.free_u else [])+[f"eta[{r+1},{c+1}]" for r,c in zip(*s.pairs)]
def box_stationarity(x,g,bounds):
 x=np.asarray(x,float);g=np.asarray(g,float);box=np.asarray(bounds,float)
 exact=g.copy();exact[(x<=box[:,0])&(g>0)]=0;exact[(x>=box[:,1])&(g<0)]=0
 scale=np.sqrt(np.finfo(float).eps)*np.maximum(1,abs(x))
 active=g.copy();active[(x-box[:,0]<=scale)&(g>0)]=0;active[(box[:,1]-x<=scale)&(g<0)]=0
 # A standard unit-step projected-gradient mapping; estimates are NEVER clipped/changed.
 mapping=x-np.minimum(np.maximum(x-g,box[:,0]),box[:,1])
 return dict(raw=g,exact=exact,numerical_active=active,mapping=mapping)
def derivative_audit(obj,x,bounds):
 value,g=obj.evaluate(x);box=np.asarray(bounds,float);metrics=box_stationarity(x,g,bounds);projected=metrics["mapping"]
 checks=[]
 for step in (1e-5,5e-6):
  numerical=approx_derivative(lambda v:obj.evaluate(v)[0],x,method="3-point",abs_step=step,bounds=(box[:,0],box[:,1])).ravel()
  checks.append(dict(step=step,max_absolute=float(np.max(abs(g-numerical))),existing_derivative_contract=bool(np.allclose(g,numerical,atol=2e-6,rtol=2e-5))))
 idx=int(np.argmax(abs(projected)))
 return dict(logLik=-value,physical_gradient=g.tolist(),strict_equality_projected_gradient=metrics["exact"].tolist(),numerically_active_projected_gradient=metrics["numerical_active"].tolist(),unit_step_gradient_mapping=projected.tolist(),projection_definition="x - projection_box(x - gradient); no parameter/output clipping",strict_equality_score_max=float(np.max(abs(metrics["exact"]))),numerically_active_score_max=float(np.max(abs(metrics["numerical_active"]))),max_projected_score=float(np.max(abs(projected))),max_normalized_projected_score=float(np.max(abs(projected))/len(obj.data)),max_projected_coordinate=names(obj.spec)[idx],finite_difference=checks,
 interpretation="Stationarity diagnostic, not convergence certification; small LL gaps do not exclude optimizer stopping error, flat curvature or weak practical identification.")
def audit_free(name):
 folder=PHASE/"free_closure"/name;record=json.loads((folder/"report.json").read_text());cfg=json.loads((folder/"settings.json").read_text())
 assert cfg["data_sha256"]==sha(folder/"data.csv") and cfg["criteria_sha256"]==sha(CRITERIA)
 s,supported=physics(cfg);data=pd.read_csv(folder/"data.csv").to_numpy()
 assert data.shape==(cfg["N"],cfg["J"]) and np.isin(data,[0,1]).all()
 obj=E.Objective(data,s,cfg["n_quadpts"]);trace=pd.read_csv(folder/"trace.csv").to_numpy()
 result=dict(name=name,original=record,optimizer_boxes_supported=supported,original_python_vector_archived=(folder/"python_parameters.npy").exists(),data_sha256=sha(folder/"data.csv"),frozen_files={str(p.relative_to(ROOT)):sha(p) for p in folder.rglob("*") if p.is_file()},checks={})
 pre=folder/"preflight";px,pm=pack_reference(s,pre);pp,ii,pg,pw=reference_arrays(pre,cfg)
 result["fixed_preflight"]={"probability":discrepancies(E.probabilities(s,px,trace),pp,C["mapping_probability"]),"information":discrepancies(E.information(s,px,trace),ii,C["mapping_information"]),"prior":discrepancies(obj.masses(s.unpack(px)[-1]),pw,C["mapping_prior_mass"])}
 rx,rm=pack_reference(s,folder/"fit");rp,rI,rgrid,rw=reference_arrays(folder/"fit",cfg)
 rll,rmu,rcov=posterior(data,rgrid,rw,obj.grid.nodes)
 result["R_point_checks"]={"probability":discrepancies(E.probabilities(s,rx,trace),rp,C["mapping_probability"]),"information":discrepancies(E.information(s,rx,trace),rI,C["mapping_information"]),"prior":discrepancies(obj.masses(s.unpack(rx)[-1]),rw,C["mapping_prior_mass"]),"covariance":discrepancies(s.covariance(s.unpack(rx)[-1]),rm["covariance"],C["calibration_covariance"]),"native_common_LL":discrepancies([rll],[rm["logLik"]],C["native_common_logLik"]),"same_objective_LL":discrepancies([-obj.evaluate(rx)[0]],[rll],C["native_common_logLik"])}
 result["R_metadata"]=rm
 if record["status"]=="FAIL":
  result["derivatives_at_R"]=derivative_audit(obj,rx,cfg["bounds"])
  result["Hessian_at_R"]=hessian(obj,rx,cfg["bounds"])
 return result
def cache_fit(name,out):
 if name not in RECOVERY_NAMES:raise ValueError("Only the two preregistered missing-cache reconstructions are authorized")
 folder=PHASE/"free_closure"/name;cfg=json.loads((folder/"settings.json").read_text())
 dest=Path(out)/name/"PYTHON_FIT.json"
 if dest.exists():
  saved=json.loads(dest.read_text());assert saved["settings_sha256"]==sha(folder/"settings.json");return saved,0
 frozen=HERE/"CACHED_PYTHON_FITS.json"
 if frozen.exists():
  records=json.loads(frozen.read_text())
  if name not in records:raise RuntimeError("Frozen cache missing; no refit fallback")
  saved=records[name];assert saved["settings_sha256"]==sha(folder/"settings.json");dump(dest,saved);return saved,0
 assert not (folder/"python_parameters.npy").exists(),"Use existing original cache instead"
 spec=E.Specification(np.asarray(cfg["pattern"]),cfg["family"],True,cfg["free_c"],cfg["free_u"],c=cfg["c"],u=cfg["u"],c_bounds=tuple(cfg["c_bounds"]),u_bounds=tuple(cfg["u_bounds"]))
 start,bounds=spec.start_bounds();np.testing.assert_array_equal(start,cfg["start"]);np.testing.assert_array_equal(bounds,cfg["bounds"])
 began=time.monotonic()
 fit=E.fit(pd.read_csv(folder/"data.csv"),spec,n_quadpts=cfg["n_quadpts"],max_iter=2000,tol=1e-13,start=start)
 saved={k:v for k,v in fit.items() if k not in ("objective","specification")}
 saved.update(settings_sha256=sha(folder/"settings.json"),data_sha256=sha(folder/"data.csv"),seconds=time.monotonic()-began,reason="Necessary missing-cache reconstruction; original vectors were not persisted; not fresh statistical confirmation")
 dump(dest,saved) # Persist even a nonconverged result BEFORE comparison.
 print("PHASE3_PYTHON_CACHE="+json.dumps(dict(name=name,fit=saved),default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v)),flush=True)
 return json.loads(dest.read_text()),1
def recover_compare(name,out):
 saved,count=cache_fit(name,out);folder=PHASE/"free_closure"/name;cfg=json.loads((folder/"settings.json").read_text());s,_=physics(cfg)
 data=pd.read_csv(folder/"data.csv").to_numpy();obj=E.Objective(data,s,cfg["n_quadpts"]);x=np.asarray(saved["parameters"]);rx,rm=pack_reference(s,folder/"fit")
 trace=pd.read_csv(folder/"trace.csv").to_numpy();rp,rI,rgrid,rw=reference_arrays(folder/"fit",cfg);rll,rmu,rcov=posterior(data,rgrid,rw,obj.grid.nodes)
 mu,pcov=E.eap(obj,x);pI=E.information(s,x,trace);pp=E.probabilities(s,x,trace);pll=-obj.evaluate(x)[0]
 checks={"parameters":discrepancies(x,rx,C["calibration_parameters"]),"probabilities":discrepancies(pp,rp,C["calibration_probability"]),"information":discrepancies(pI,rI,C["calibration_information"]),"covariance":discrepancies(s.covariance(s.unpack(x)[-1]),rm["covariance"],C["calibration_covariance"]),"EAP":discrepancies(mu,rmu,C["calibration_EAP"]),"posterior_SD":discrepancies(np.sqrt(np.diagonal(pcov,axis1=1,axis2=2)),np.sqrt(np.diagonal(rcov,axis1=1,axis2=2)),C["calibration_posterior_SD"]),"common_logLik":discrepancies([pll],[rll],C["common_logLik"]),"R_native_LL":discrepancies([rll],[rm["logLik"]],C["native_common_logLik"]),"Python_native_LL":discrepancies([pll],[saved["logLik"]],C["native_common_logLik"])}
 expected=s.n_parameters
 for meta in (saved,rm):
  np.testing.assert_allclose(meta["AIC"],-2*meta["logLik"]+2*expected,atol=1e-6,rtol=0)
  np.testing.assert_allclose(meta["BIC"],-2*meta["logLik"]+np.log(len(data))*expected,atol=1e-6,rtol=0)
 passing=saved["converged"] and rm["converged"] and rm["constraints_valid"] and all(v["status"]=="PASS" for v in checks.values())
 r=dict(name=name,status="SCOPED NUMERICAL PASS / NOT INFERENTIALLY CERTIFIED" if passing else "FAIL / NOT CERTIFIED",Python=saved,R=rm,checks=checks,new_Python_calibrations=count,new_R_calibrations=0,parameter_count=expected,AIC_difference=saved["AIC"]-rm["AIC"],BIC_difference=saved["BIC"]-rm["BIC"],TIF_max_difference=float(np.max(abs(pI.sum(1)-rI.sum(1)))),posterior_covariance_max_difference=float(np.max(abs(pcov-rcov))),measured_only=["TIF","posterior covariance"],MAP="WITHHELD",persons=len(data))
 dump(Path(out)/name/"COMPARISON.json",r)
 pd.DataFrame(x,columns=["Parameter"]).to_csv(Path(out)/name/"python_parameters.csv",index=False)
 rows=pd.DataFrame({"Row":np.arange(len(data)),**{f"EAP_F{d+1}":mu[:,d] for d in range(s.q)},**{f"Posterior_SD_F{d+1}":np.sqrt(pcov[:,d,d]) for d in range(s.q)}})
 rows.to_csv(Path(out)/name/"person_scores.csv",index=False,float_format="%.17g")
 return r
def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);began=time.monotonic()
 assert sha(CRITERIA)==EXPECTED_CRITERIA
 assert scipy.__version__=="1.17.1" and __import__("mirt").__version__=="1.2.0"
 history=historical();free=[audit_free(n) for n in FREE_NAMES];recovered=[recover_compare(n,out) for n in RECOVERY_NAMES]
 matrix=[]
 for k,v in sorted(history.items()):
  matrix.append(dict(family=k[0],q=k[1],within=k[2],free_c=k[3],free_u=k[4],decision="HISTORICAL SCOPED NUMERICAL PASS",source="Retained accepted reference report; no recalibration",converged_R=v["R"]["converged"],converged_Python=v["Python"]["converged"],limits="Historical numerical scope only; no new inferential claim"))
 for item in free:
  r=item["original"];cfg=r["settings"];new=next((x for x in recovered if x["name"]==item["name"]),None)
  matrix.append(dict(name=item["name"],family=cfg["family"],q=cfg["q"],within=cfg["within"],free_c=cfg["free_c"],free_u=cfg["free_u"],decision=new["status"] if new else "WITHHELD / ORIGINAL FAIL",original_status=r["status"],converged_R=r["R"]["converged"],converged_Python=r["Python"]["converged"],optimizer_boxes_supported=item["optimizer_boxes_supported"],limits="No inference; unsupported overlapping free-4PL optimizer boxes remain disabled" if cfg["free_u"] else "No inference"))
 assert len(matrix)==16
 all_mapping=all(v["status"]=="PASS" for f in free for group in ("fixed_preflight","R_point_checks") for v in f[group].values())
 report=dict(status="AUDITED / SCOPED / FOUR ORIGINAL FAILURES WITHHELD" if all_mapping and all(x["status"].startswith("SCOPED NUMERICAL PASS") for x in recovered) else "AUDIT LIMITATION / NOT CERTIFIED",matrix=matrix,free=free,recovered=recovered,new_Python_calibrations=sum(x["new_Python_calibrations"] for x in recovered),new_R_calibrations=0,Monte_Carlo_campaigns=0,seconds=time.monotonic()-began,versions=dict(Python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__),protocol_sha256=sha(HERE/"PROTOCOL.md"),criteria_sha256=sha(CRITERIA),source_sha256={p:sha(ROOT/p) for p in ("core/irt_multidim_general.py","validation/mirt_phase3/independent_audit/audit.py","validation/mirt_phase3/reference.R")},execution_head=os.environ.get("GITHUB_SHA","UNKNOWN"),Phase2="NOT INTEGRATED: merge blocked until coordination/compatibility verification",certification="No new inferential certification; no TIF/posterior-covariance certification; unsupported outputs withheld")
 dump(out/"REPORT.json",report)
 files={str(p.relative_to(out)):p.read_text() for p in out.rglob("*") if p.is_file() and p.suffix in (".json",".csv")}
 archive=dict(report=report,files=files,sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()})
 print("PHASE3_AUDIT_SUMMARY="+json.dumps({k:v for k,v in report.items() if k not in ("free","recovered")}))
 print("PHASE3_AUDIT_ARCHIVE="+json.dumps(archive,separators=(",",":")))
 return report
def _pinned(path):
 from validation.mirt_phase3.independent_audit.amendment import original_bytes
 return hashlib.sha256(original_bytes(ROOT,str(Path(path).relative_to(ROOT)))).hexdigest()
def verify(path):
 a=json.loads(Path(path).read_text());r=a["report"]
 assert r["criteria_sha256"]==sha(CRITERIA)==EXPECTED_CRITERIA
 assert r["protocol_sha256"]==sha(HERE/"PROTOCOL.md")
 assert len(r["matrix"])==16 and r["new_R_calibrations"]==0 and r["Monte_Carlo_campaigns"]==0
 for name,text in a["files"].items():assert hashlib.sha256(text.encode()).hexdigest()==a["sha256"][name],name
 for source,expected in r["source_sha256"].items():assert _pinned(ROOT/source)==expected,source
 for item in r["free"]:
  for filename,expected in item["frozen_files"].items():assert _pinned(ROOT/filename)==expected,filename
 return dict(integrity="PASS",status=r["status"],new_calibrations=0)
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--execute",type=Path);p.add_argument("--verify",type=Path);a=p.parse_args()
 if a.execute:
  result=run(a.execute)
  raise SystemExit(0 if result["status"].startswith("AUDITED") else 1)
 elif a.verify:print(json.dumps(verify(a.verify)))
 else:p.error("Explicit execute or verify required")
