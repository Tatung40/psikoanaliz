"""One frozen M255 MAP comparison using the ACTUAL production report."""
import argparse,hashlib,inspect,io,json,os,platform,sys,time
from pathlib import Path
import numpy as np,pandas as pd,mirt
from mirt.results.fit_result import FitResult
from core.irt_multidim import report as production_report
from core.irt_mirt_scoring import scoring_fit
from core.irt_mirt_scoring_refinement import posterior_qgh,projected_gradient,KKT_LIMIT
from validation.mirt_numerical_closure.micro_fixed import derivative_audit
from validation.mirt_numerical_closure.runner import put,rrun
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def execute(out):
 start=time.monotonic();out=Path(out);out.mkdir(parents=True,exist_ok=False)
 frozen=json.loads((HERE/"MICRO_EVIDENCE.json").read_text())
 for name,text in frozen["files"].items():
  assert hashlib.sha256(text.encode()).hexdigest()==frozen["sha256"][name],name
  if name.startswith("M255_fixed/"):
   p=out/name[len("M255_fixed/"):];p.parent.mkdir(exist_ok=True,parents=True);p.write_text(text)
 x=pd.read_csv(out/"data.csv");ids=pd.read_csv(out/"ids.csv").ID.tolist()
 cfg=json.loads((out/"settings.json").read_text())
 native=FitResult.from_dict(json.loads((out/"Python/fit.json").read_text()))
 pars=pd.read_csv(out/"evaluate_saved/parameters.csv")
 payload=native.to_dict(include_standard_errors=False)
 from validation.mirt_cfa_phase2.runner import reference_parameter_payload,discrepancy
 payload["parameters"]=reference_parameter_payload("GPCM",pars[["a1","a2"]],pars.filter(regex="^d"))
 meta=json.loads((out/"evaluate_saved/metadata.json").read_text())
 payload["latent_covariance"]=meta["covariance"]
 fixed=FitResult.from_dict(payload);before=json.dumps(fixed.to_dict(include_standard_errors=False),sort_keys=True)
 pd.read_csv(out/"evaluate_saved/map.csv").to_csv(out/"raw_R_map.csv",index=False,float_format="%.17g")
 traces=[]
 def profile(frame,event,arg):
  if (event=="return" and frame.f_code.co_name=="_score_multidimensional"
      and frame.f_code.co_filename.replace("\\","/").endswith("/mirt/scoring/map.py")):
   result=frame.f_locals.get("result")
   if result is not None:
    traces.append(dict(pattern=np.asarray(frame.f_locals["responses"]).tolist(),
      optimizer="scipy.optimize.minimize / L-BFGS-B / native default numerical jac",
      success=bool(result.success),status=int(result.status),message=str(result.message),
      jac=np.asarray(result.jac).tolist(),x=np.asarray(result.x).tolist(),nit=int(result.nit),
      nfev=int(result.nfev),fun=float(result.fun)))
 previous=sys.getprofile()
 try:
  sys.setprofile(profile)
  actual=production_report(dict(fit=fixed,coded=x,model="GPCM",labels=tuple(cfg["category_labels"]),
     pattern=np.asarray(cfg["pattern"],bool),covariance=np.asarray(meta["covariance"]),
     syntax=cfg["syntax"],settings=dict(n_quadpts=15,max_iter=1000,tol=1e-7),correlated=True),person_ids=ids)
 finally:sys.setprofile(previous)
 assert traces,"Actual native optimizer path not captured"
 assert before==json.dumps(fixed.to_dict(include_standard_errors=False),sort_keys=True)
 modes=actual["tables"]["MAP"];diag=actual["tables"]["MAPDiagnostics"]
 assert modes.ID.tolist()==diag.ID.tolist()==ids
 modes.to_csv(out/"production_MAP.csv",index=False,float_format="%.17g")
 diag.to_csv(out/"production_MAP_diagnostics.csv",index=False,float_format="%.17g")
 put(out/"native_optimizer_trace.json",traces)
 sf=scoring_fit(fixed);S=np.asarray(meta["covariance"]);precision=np.linalg.inv(S);mean=np.zeros(2)
 # Audit ACTUAL exported modes with the exact physical score.
 residuals=[];objectives=[]
 for n,t in enumerate(modes[["F1","F2"]].to_numpy()):
  if np.isfinite(t).all():
   v,g,h=posterior_qgh(sf.model,x.iloc[n].to_numpy(),t,mean,precision)
   residuals.append(projected_gradient(t,g,(-6,6)));objectives.append(v)
  else:
   residuals.append(None);objectives.append(None)
 rrun([HERE/"map_kkt.R",out,ROOT],out/"reference_logs",180)
 rr=pd.read_csv(out/"analytic_MAP/map.csv");rd=json.loads((out/"analytic_MAP/diagnostics.json").read_text())
 assert rr.ID.tolist()==ids
 tol=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())["calibration_EAP"]
 finite=all(v is not None for v in residuals)
 check=discrepancy(modes[["F1","F2"]],rr[["F1","F2"]],tol) if finite else dict(status="FAIL / WITHHELD",max_absolute=None,tolerance=tol)
 objective_check=discrepancy(objectives,rr.Objective,1e-8) if finite else dict(status="FAIL / WITHHELD",max_absolute=None,tolerance=1e-8)
 derivative=derivative_audit(x.iloc[0].to_numpy(),sf.model.parameters["discrimination"],sf.model.parameters["steps"],S)
 valid=(finite and diag.Refinement_success.all() and max(residuals)<=KKT_LIMIT and
        (rr.Convergence==0).all() and rr.Projected_gradient.max()<=KKT_LIMIT and
        check["status"]==objective_check["status"]=="PASS" and
        all(z["score_error"]<=1e-5 and z["hessian_error"]<=1e-4 for z in derivative) and
        all(z["score_error"]<=1e-5 for z in rd["gradient_audit"]))
 report=dict(status="PASS / SCOPED CONDITIONAL MAP NUMERICAL" if valid else "FAIL / M255 MAP WITHHELD",
  Python_max_projected_gradient=float(max(residuals)) if finite else None,R_max_projected_gradient=float(rr.Projected_gradient.max()),
  R_all_converged=bool((rr.Convergence==0).all()),coordinate=check,objective=objective_check,
  Python_refined_rows=int((diag.Refinement_steps>0).sum()),native_optimizer_traces=len(traces),
  raw_python_max_gradient=float(diag.Raw_projected_gradient.max()),R_diagnostics=rd,
  derivative_audit=derivative,N=len(x),item_calibrations=0,Monte_Carlo=0,
  protocol_sha256=digest(HERE/"MAP_KKT_PROTOCOL.md"),original_negative_evidence_sha256=digest(HERE/"MICRO_EVIDENCE.json"),
  source_sha256={p:digest(ROOT/p) for p in ("core/irt_multidim.py","core/irt_mirt_scoring_refinement.py")},
  execution_head=os.environ.get("GITHUB_SHA"),run_id=os.environ.get("GITHUB_RUN_ID"),seconds=time.monotonic()-start,
  versions=dict(Python=platform.python_version(),mirt=mirt.__version__,numpy=np.__version__),
  scope="M255 cached R coefficients, same32 diagnostic rows; actual production report; no private real-data calibration or frequentist coverage claim")
 put(out/"MAP_KKT_REPORT.json",report)
 files={str(p.relative_to(out)):p.read_text() for p in sorted(out.rglob("*")) if p.is_file() and p.suffix in (".json",".csv",".log",".txt") and p.stat().st_size<2_000_000 and "information.csv" not in p.name}
 archive=dict(report=report,files=files,sha256={n:hashlib.sha256(t.encode()).hexdigest() for n,t in files.items()})
 put(out/"MAP_KKT_EVIDENCE.json",archive);print("MAP_KKT_REPORT="+json.dumps(report,allow_nan=False))
 return 0 if valid else 1
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--execute",required=True,type=Path)
 raise SystemExit(execute(p.parse_args().execute))
