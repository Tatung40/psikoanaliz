"""One registered own-start high-precision EFA continuation per engine."""
import argparse,json,os,shutil,time,traceback,subprocess
from pathlib import Path
import mirt,numpy as np,pandas as pd
from mirt.models.polytomous import GeneralizedPartialCredit
from mirt.results.fit_result import FitResult
from core.mirt_advanced import HIGH_PRECISION
from validation.mirt_cfa_phase2 import runner as H
from validation.mirt_numerical_closure import efa_gpcm as E
ROOT=Path(__file__).resolve().parents[2]
def execute(source,out):
 old=E.verify(source)
 assert old["status"]=="FAIL" and old["checks"]["probability"]["status"]=="FAIL"
 assert all(v["status"]=="PASS" for k,v in old["checks"].items() if k!="probability" and v["status"]!="MEASURED / NOT CERTIFIED")
 assert old["Python"]["converged"] and old["R"]["converged"] and old["parameter_count"]["valid"]
 out.mkdir(parents=True,exist_ok=False);began=time.monotonic()
 ledger={"Python_continuation_attempts":0,"R_continuation_attempts":0,"Monte_Carlo":0,
  "default_cache_manifest_sha256":H.digest(source/"MANIFEST.json"),
  "protocol_sha256":H.digest(ROOT/"validation/mirt_numerical_closure/EFA_PRECISION_AMENDMENT.md"),
  "source_head":os.environ.get("GITHUB_SHA"),"run_id":os.environ.get("GITHUB_RUN_ID")}
 for n in ("data.csv","raw.csv","ids.csv","integration.csv","trace.csv"):shutil.copyfile(source/n,out/n)
 cfg=H.read(source);cfg.update(tol=HIGH_PRECISION["tol"],max_iter=HIGH_PRECISION["max_iter"],precision_profile=dict(HIGH_PRECISION))
 H.dump(out/"settings.json",cfg)
 try:
  cold=FitResult.from_dict(json.loads((source/"Python/raw_fit.json").read_text()))
  pattern=np.asarray(cfg["pattern"],bool)
  engine=GeneralizedPartialCredit(15,5,n_factors=2,item_names=list(pd.read_csv(out/"data.csv").columns))
  engine.set_free_parameter_masks(cold.model.free_parameter_masks)
  est=mirt.EMEstimator(n_quadpts=15,**HIGH_PRECISION,compute_standard_errors=False,accelerate="none")
  ledger["Python_continuation_attempts"]=1;t=time.monotonic()
  result=est.fit(engine,pd.read_csv(out/"data.csv").to_numpy(),start=dict(cold.model.parameters))
  ledger["Python_seconds"]=time.monotonic()-t
  E.save_python(out/"Python",result,pd.read_csv(out/"data.csv").to_numpy(),pd.read_csv(out/"ids.csv").ID.tolist(),cfg)
  # R starts only from its OWN saved adjacent category coefficients.
  shutil.copyfile(source/"fit/parameters.csv",out/"start.csv")
  ledger["R_start_sha256"]=H.digest(out/"start.csv")
  t=time.monotonic()
  E.run_r(out,"fit")
  ledger["R_seconds"]=time.monotonic()-t
  report=E.compare_calibration(out)
  report["precision_profile"]=dict(HIGH_PRECISION)
  report["default_failure_preserved"]=True
  report["native_logLik_improvement"]={
   "Python":report["Python"]["logLik"]-old["Python"]["logLik"],
   "R":report["R"]["logLik"]-old["R"]["logLik"]}
  H.dump(out/"comparison.json",report);ledger["decision"]=report["status"]
 except Exception:
  (out/"error.log").write_text(traceback.format_exc());ledger["decision"]="FAIL / PRESERVED"
 finally:
  ledger["R_continuation_attempts"]=int((out/"fit/CALIBRATION_ATTEMPTED").exists())
  ledger["seconds"]=time.monotonic()-began;H.dump(out/"execution.json",ledger)
  H.dump(out/"MANIFEST.json",{str(p.relative_to(out)):H.digest(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name!="MANIFEST.json"})
 return ledger
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 print(json.dumps(execute(a.source,a.out)))
