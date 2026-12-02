"""Frozen independent R numerical evidence reused without any calibration."""
import io,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import mirt
from mirt.results.fit_result import FitResult
from core.irt_mirt_scoring import scoring_fit
from validation.mirt_cfa_phase2 import runner as H
from validation.mirt_numerical_closure.runner import audit
ROOT=Path(__file__).resolve().parents[1]
def document():return json.loads((ROOT/"validation/mirt_numerical_closure/EVIDENCE.json").read_text())
def test_permanent_numerical_evidence_integrity_and_failed_gates_preserved():
 a=audit(ROOT/"validation/mirt_numerical_closure/EVIDENCE.json")
 assert a["integrity"]=="PASS" and a["new_calibrations"]==0
 assert a["EFA_default"]=="FAIL / PRESERVED" and a["EFA_precision"].startswith("PASS")
 assert document()["primary"]["report"]["new_calibrations"]=={"Python":0,"R":1}
def test_actual_R_scoring_rows_match_exact_library_posterior_without_fitting(monkeypatch):
 a=document()["primary"];f=a["files"];base="M255_2F_GPCM/"
 def forbidden(*a,**kw):raise AssertionError("Numerical cache regression must not calibrate")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 old=FitResult.from_dict(json.loads(f[base+"Python/fit.json"]))
 pars=pd.read_csv(io.StringIO(f[base+"fit/parameters.csv"]))
 payload=old.to_dict(include_standard_errors=False)
 payload["parameters"]=H.reference_parameter_payload("GPCM",pars[["a1","a2"]].to_numpy(),pars.filter(regex="^d").to_numpy())
 payload["latent_covariance"]=json.loads(f[base+"fit/metadata.json"])["covariance"]
 fitted=FitResult.from_dict(payload)
 x=pd.read_csv(io.StringIO(f[base+"data.csv"])).to_numpy()
 ids=pd.read_csv(io.StringIO(f[base+"ids.csv"])).ID.tolist()
 actual=pd.read_csv(io.StringIO(f[base+"evaluate_saved/eap.csv"]))
 assert len(x)==375 and actual.ID.tolist()==ids
 score=mirt.fscores(scoring_fit(fitted),x,method="EAP",n_quadpts=15,person_ids=ids)
 criteria=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())
 np.testing.assert_allclose(score.theta,actual[["F1","F2"]],atol=criteria["calibration_EAP"],rtol=0)
 np.testing.assert_allclose(score.standard_error,actual[["SD1","SD2"]],atol=criteria["calibration_posterior_SD"],rtol=0)
def test_cached_complete_3D_PCM_GPCM_scoring_remains_within_existing_R_error_bound():
 a=json.loads((ROOT/"validation/mirt_cfa_phase2/EVIDENCE.json").read_text())
 criteria=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())
 for name in ("PCM","GPCM"):
  record=a["report"]["models"][name];assert record["status"].startswith("PASS")
  fitted=FitResult.from_dict(json.loads(a["files"][name+"/Python/fit.json"]))
  x=pd.read_csv(io.StringIO(a["files"][name+"/data.csv"])).to_numpy()
  before=mirt.fscores(fitted,x,method="EAP",n_quadpts=15)
  after=mirt.fscores(scoring_fit(fitted),x,method="EAP",n_quadpts=15)
  # Triangle bound reuses the actual original independent R max discrepancy;
  # no new R outputs or person-coverage certificate are invented.
  e=float(np.max(np.abs(before.theta-after.theta)))+record["checks"]["EAP"]["max_absolute"]
  s=float(np.max(np.abs(before.standard_error-after.standard_error)))+record["checks"]["SD"]["max_absolute"]
  assert e<=criteria["calibration_EAP"] and s<=criteria["calibration_posterior_SD"]
