"""Production no-refit report/export contracts for exact GPCM scoring."""
import io,json
import numpy as np
import pandas as pd
import mirt
from mirt.models.polytomous import GeneralizedPartialCredit
from mirt.results import FitResult
from core import irt_multidim
from core.irt_mirt_scoring import scoring_fit
from core.irt_mirt_diagnostics import _posterior_covariance

def example():
 model=GeneralizedPartialCredit(2,4,n_factors=2,item_names=["A","B"])
 model.set_parameters(discrimination=np.array([[5.,0.],[0.,5.]]),steps=np.zeros((2,3)))
 model._is_fitted=True
 fit=FitResult(model=model,log_likelihood=-123.,n_iterations=0,converged=True,
    standard_errors={},aic=260.,bic=270.,n_observations=4,n_parameters=model.n_parameters,
    latent_mean=np.zeros(2),latent_covariance=np.array([[1.,.3],[.3,1.]]))
 x=pd.DataFrame([[3,0],[0,3],[1,2],[2,1]],columns=["A","B"],index=["p9","p2","p8","p1"])
 return dict(fit=fit,raw_fit=fit,coded=x,labels=["0","1","2","3"],pattern=np.eye(2,dtype=bool),
   covariance=fit.latent_covariance,model="GPCM",syntax="fixture only",correlated=True,
   settings=dict(n_quadpts=15,max_iter=1000,tol=1e-7))

def test_report_posterior_and_exports_share_exact_scoring_without_refit(monkeypatch):
 outcome=example();fit=outcome["fit"];ids=outcome["coded"].index.tolist()
 before=json.dumps(fit.to_dict(include_standard_errors=False),sort_keys=True)
 def forbidden(*a,**kw):raise AssertionError("post-fit reporting must not calibrate")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 result=irt_multidim.report(outcome,person_ids=ids)
 expected=mirt.fscores(scoring_fit(fit),outcome["coded"].to_numpy(),method="EAP",n_quadpts=15,person_ids=ids)
 eap=result["tables"]["EAP"]
 assert eap.ID.tolist()==ids
 np.testing.assert_allclose(eap[["F1","F2"]],expected.theta,atol=1e-12,rtol=0)
 np.testing.assert_allclose(eap[["Posterior_SD_F1","Posterior_SD_F2"]],expected.standard_error,atol=1e-12,rtol=0)
 assert result["metadata"]["LogLik"]==-123.
 assert result["metadata"]["Scoring_likelihood"].startswith("Exact log-space")
 summary=result["tables"]["Summary"].set_index("Setting").Value
 assert summary["Scoring_likelihood"].startswith("Exact log-space")
 pc=_posterior_covariance(outcome,result["tables"],ids)
 for j in (1,2):
  np.testing.assert_allclose(pc.loc[(pc.Row==j)&(pc.Column==j),"Covariance"],
    eap[f"Posterior_SD_F{j}"]**2,atol=1e-10,rtol=0)
 csv=pd.read_csv(io.StringIO(eap.to_csv(index=False)))
 stream=io.BytesIO()
 with pd.ExcelWriter(stream,engine="openpyxl") as writer:
  eap.to_excel(writer,sheet_name="EAP",index=False)
  result["tables"]["Summary"].to_excel(writer,sheet_name="Summary",index=False)
 excel=pd.read_excel(io.BytesIO(stream.getvalue()),sheet_name="EAP")
 for exported in (csv,excel):
  assert exported.ID.tolist()==ids
  np.testing.assert_allclose(exported[["F1","F2"]],expected.theta,atol=1e-12,rtol=0)
 from core.irt_mirt_production import refresh_policy
 scoped=refresh_policy(outcome,result)
 row=scoped["tables"]["Output_scope"].set_index("Output").loc["Test/directional information"]
 assert row.Numerical_status=="DESCRIPTIVE IDENTITY / NOT INDEPENDENTLY CERTIFIED"
 assert row.Inferential_status=="WITHHELD"
 assert before==json.dumps(fit.to_dict(include_standard_errors=False),sort_keys=True)

def test_scoring_is_postprocess_and_part_of_report_cache_fingerprint(monkeypatch):
 from core.academic_screen_results import primary
 from core import irt_mirt_policy as P
 assert not primary(dict(module="core.irt_mirt_scoring",function="scoring_fit"))
 # File content affects the existing cache fingerprint, without changing fits.
 from pathlib import Path
 target=P.ROOT/"core/irt_mirt_scoring.py";original=Path.read_bytes
 before=P.evidence_fingerprint()
 def altered(path):
  value=original(path)
  return value+b"\n# changed scoring source" if path==target else value
 monkeypatch.setattr(Path,"read_bytes",altered)
 assert P.evidence_fingerprint()!=before

def test_calibration_source_and_reproducibility_are_preserved():
 from pathlib import Path
 import hashlib
 from core import reproducible as R
 root=Path(__file__).resolve().parents[1]
 baseline=(root/"validation/mirt_numerical_closure/BASELINE_IRT_MULTIDIM.py.txt").read_bytes()
 assert hashlib.sha1(b"blob "+str(len(baseline)).encode()+b"\0"+baseline).hexdigest()=="87ce16f9f52ae54f764eb47dcd8919bc49be9b4f"
 current=(root/"core/irt_multidim.py").read_bytes()
 assert current.split(b"\ndef report(")[0]==baseline.split(b"\ndef report(")[0]
 hashes=R.runtime_hashes([dict(module="core.irt_multidim",function="fit")])
 assert "core/irt_mirt_scoring.py" in hashes

def test_native_source_amendment_supports_both_digest_families():
 from pathlib import Path
 import hashlib
 from validation.source_pins import matches
 root=Path(__file__).resolve().parents[1]
 before=(root/"validation/mirt_numerical_closure/BASELINE_IRT_MULTIDIM.py.txt").read_bytes()
 after=(root/"core/irt_multidim.py").read_bytes()
 blob=lambda raw:hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
 for digest in (blob,lambda raw:hashlib.sha256(raw).hexdigest()):
  assert matches("core/irt_multidim.py",digest(before),digest(after))

def test_native_nominal_scoring_identity_is_preserved():
 from types import SimpleNamespace
 from mirt.models.polytomous import NominalResponseModel
 proxy=SimpleNamespace(model=NominalResponseModel(2,4,n_factors=2))
 assert scoring_fit(proxy) is proxy

def test_other_family_report_metadata_matches_original_contract_exactly():
 from pathlib import Path
 import io
 from mirt.results.fit_result import FitResult
 root=Path(__file__).resolve().parents[1]
 reference={}
 exec(compile((root/"validation/mirt_numerical_closure/BASELINE_IRT_MULTIDIM.py.txt").read_text(),"<baseline MIRT>","exec"),reference)
 old=json.loads((root/"validation/mirt_cfa_phase2/EVIDENCE.json").read_text())
 for model in ("2PL","GRM"):
  f=FitResult.from_dict(json.loads(old["files"][model+"/Python/fit.json"]))
  f.converged=False  # metadata/parameter contract only: no scoring or calibration
  cfg=json.loads(old["files"][model+"/settings.json"])
  coded=pd.read_csv(io.StringIO(old["files"][model+"/data.csv"]))
  outcome=dict(fit=f,coded=coded,model=model,pattern=np.asarray(cfg["pattern"],bool),
    covariance=np.asarray(old["report"]["models"][model]["Python"]["covariance"]),
    labels=cfg["category_labels"],syntax=cfg["syntax"],
    settings=dict(n_quadpts=15,max_iter=1000,tol=1e-7),correlated="full")
  before=reference["report"](outcome);after=irt_multidim.report(outcome)
  assert before["metadata"]==after["metadata"]
  assert "Scoring_likelihood" not in after["metadata"] and "Scoring_scope" not in after["metadata"]
  for name in before["tables"]:pd.testing.assert_frame_equal(before["tables"][name],after["tables"][name])
