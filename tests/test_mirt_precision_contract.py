"""Native high-precision API contracts with cached fits: ZERO calibrations."""
import io,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import mirt
from mirt.results.fit_result import FitResult
from core import irt_multidim as native,mirt_advanced as advanced
ROOT=Path(__file__).resolve().parents[1]
def evidence():return json.loads((ROOT/"validation/mirt_numerical_closure/EVIDENCE.json").read_text())
def test_GPCM_production_profile_matches_executed_native_continuation_contract(monkeypatch):
 d=evidence();f=d["efa"]["files"];hp=d["efa_precision"]["files"]
 cold=FitResult.from_dict(json.loads(f["Python/raw_fit.json"]))
 final=FitResult.from_dict(json.loads(hp["Python/raw_fit.json"]))
 coded=pd.read_csv(io.StringIO(f["data.csv"]));raw=coded+1
 cfg=json.loads(f["settings.json"]);pattern=np.asarray(cfg["pattern"],bool)
 base=dict(model="GPCM",fit=cold,raw_fit=cold,coded=coded,labels=list("12345"),pattern=pattern,
   covariance=np.eye(2),settings=dict(n_quadpts=15,max_iter=1000,tol=1e-7),exploratory=True,correlated=False)
 seen=[]
 def fit(data,model,p,**kw):
  pd.testing.assert_frame_equal(pd.DataFrame(data),raw)
  assert model=="GPCM" and np.array_equal(p,pattern)
  assert kw==dict(exploratory=True,correlated=False,n_quadpts=15,max_iter=1000,tol=1e-7)
  seen.append("cold");return base
 class Est:
  def __init__(self,**kw):
   assert kw==dict(n_quadpts=15,**advanced.HIGH_PRECISION,compute_standard_errors=False,accelerate="none")
  def fit(self,engine,x,start):
   assert engine.model_name=="GPCM" and engine.n_factors==2
   np.testing.assert_array_equal(x,coded.to_numpy())
   for k,v in cold.model.parameters.items():np.testing.assert_array_equal(start[k],v)
   for k,v in cold.model.free_parameter_masks.items():np.testing.assert_array_equal(engine.free_parameter_masks[k],v)
   seen.append("continuation");return final
 monkeypatch.setattr(native,"fit",fit);monkeypatch.setattr(mirt,"EMEstimator",Est)
 out=advanced.fit_gpcm_high_precision(raw,pattern)
 assert seen==["cold","continuation"] and out["fit"] is final and out["default"] is base
 assert out["settings"]["tol"]==1e-11 and out["settings"]["item_optim_ftol"]==1e-14
 assert base["settings"]["tol"]==1e-7
 assert out["status"]=="EXPERIMENTAL / NOT CERTIFIED"
 assert abs(out["diagnostics"]["logLik_improvement"]-d["efa_precision"]["report"]["native_logLik_improvement"]["Python"])<1e-10
@pytest.mark.parametrize("missing",[False,True])
def test_GRM_continuation_reuses_prepared_codes_and_informative_rows(monkeypatch,missing):
 from mirt.models.polytomous import GradedResponseModel
 codes=pd.DataFrame(np.tile(np.arange(5)[:,None],(7,6)),columns=list("ABCDEF"))
 raw=codes+1;info=np.ones(len(codes),bool)
 if missing:
  raw.iloc[0,:]=np.nan;codes.iloc[0,:]=-1;info[0]=False
  raw.iloc[1,0]=np.nan;codes.iloc[1,0]=-1
 pattern=np.ones((6,2),bool);pattern[0,1]=False
 model=GradedResponseModel(6,5,n_factors=2)
 model.set_parameters(discrimination=pattern*1.2,thresholds=np.tile(np.linspace(-1,1,4),(6,1)))
 model._is_fitted=True
 fit=FitResult(model=model,converged=True,n_iterations=1,log_likelihood=-10.,n_observations=int(info.sum()),standard_errors={},aic=20+2*model.n_parameters,bic=20+np.log(info.sum())*model.n_parameters)
 base=dict(fit=fit,coded=codes,model="GRM",pattern=pattern,settings=dict(n_quadpts=15))
 if missing:base["missing"]=dict(informative=info)
 monkeypatch.setattr(native,"fit",lambda *a,**kw:base)
 class Est:
  def __init__(self,**kw):pass
  def fit(self,engine,x,start):
   np.testing.assert_array_equal(x,codes.loc[info].to_numpy())
   assert np.max(x)==4 and (-1 in x)==missing
   return fit
 monkeypatch.setattr(mirt,"EMEstimator",Est)
 out=advanced.fit_grm_high_precision(raw,pattern,exploratory=True)
 assert out["fit"] is fit
def test_GPCM_precision_refuses_missing_and_non2D_before_any_fit(monkeypatch):
 monkeypatch.setattr(native,"fit",lambda *a,**k:pytest.fail("Unsupported precision profile must stop before fitting"))
 for raw,p in [(pd.DataFrame([[np.nan,1]]),np.eye(2)),(pd.DataFrame([[1,2,3]]),np.eye(3))]:
  with pytest.raises(ValueError):advanced.fit_gpcm_high_precision(raw,p)

def test_actual_UI_precision_path_and_exports_reuse_cached_fit_without_refitting(monkeypatch):
 from streamlit.testing.v1 import AppTest
 from core import mirt_advanced_report as advr
 from docx import Document
 import zipfile
 d=evidence();c=d["efa"]["files"];h=d["efa_precision"]["files"]
 coded=pd.read_csv(io.StringIO(c["data.csv"]));raw=coded+1
 ids=pd.read_csv(io.StringIO(c["ids.csv"])).ID.tolist();items=list(raw.columns)
 f=FitResult.from_dict(json.loads(h["Python/raw_fit.json"]));cfg=json.loads(h["settings.json"])
 outcome=dict(fit=f,raw_fit=f,coded=coded,labels=list("12345"),model="GPCM",
  pattern=np.asarray(cfg["pattern"],bool),syntax=cfg["syntax"],covariance=np.eye(2),
  settings=dict(n_quadpts=15,**advanced.HIGH_PRECISION),profile=dict(advanced.HIGH_PRECISION),
  correlated=False,exploratory=True,diagnostics=d["efa_precision"]["report"]["native_logLik_improvement"])
 calls=[]
 def cached(data,pattern,**kw):
  pd.testing.assert_frame_equal(pd.DataFrame(data),raw)
  assert kw==dict(n_quadpts=15,max_iter=1000,tol=1e-7)
  calls.append(1);return outcome
 cached.__module__=advanced.__name__;cached.__name__="fit_gpcm_high_precision"
 monkeypatch.setattr(advanced,"fit_gpcm_high_precision",cached)
 page="Çok Boyutlu MTK (MIRT)";uploaded=raw.copy();uploaded.insert(0,"ID",ids)
 at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=180)
 for k,v in dict(raw_df=uploaded,scored_df=None,item_cols=items,id_col="ID",nav_page=page).items():at.session_state[k]=v
 at.run();assert not at.exception
 at.selectbox(key="md_model").set_value("GPCM").run()
 at.selectbox(key="md_mode").set_value("Keşfedici (pozitif, üçgen)").run()
 at.selectbox(key="md_quad_2").set_value(15).run()
 at.checkbox(key="md_gpcm_hp").set_value(True).run()
 at.button(key="md_run").click().run();assert not at.exception
 assert len(calls)==1
 result=at.session_state["mirt_multidim_result"]["result"]
 assert result["metadata"]["Status"]=="EXPERIMENTAL / NOT CERTIFIED"
 assert result["metadata"]["Precision_profile"]["tol"]==1e-11
 eap=result["tables"]["EAP"];assert eap.ID.tolist()==ids
 doc=Document(io.BytesIO(at.session_state["_academic_history"][page]["docx"]));assert doc.tables
 bundle=at.session_state["mirt_multidim_result"]["bundle"]
 with zipfile.ZipFile(io.BytesIO(bundle["zip"])) as z:
  name=next(n for n in z.namelist() if n.lower().endswith("eap.csv"))
  saved=pd.read_csv(io.BytesIO(z.read(name)))
 assert saved.ID.tolist()==ids
 np.testing.assert_allclose(saved[["F1","F2"]],eap[["F1","F2"]],atol=1e-12,rtol=0)
 at.run();assert not at.exception and len(calls)==1

def test_existing_advanced_calibrations_unchanged_except_prepared_GRM_rows():
 import hashlib
 baseline=(ROOT/"validation/mirt_numerical_closure/BASELINE_MIRT_ADVANCED.py.txt").read_bytes()
 assert hashlib.sha1(b"blob "+str(len(baseline)).encode()+b"\0"+baseline).hexdigest()=="42b38f6206bca2e66918b4d8134b2c62b92bc8d6"
 before=baseline.decode()
 before=before.replace('    x = pd.DataFrame(data).to_numpy()\n    f0 = base["fit"]',
  '    coded = base["coded"]  # same coding and informative calibration rows as the default fit\n    x = np.asarray(coded if base.get("missing") is None else coded.loc[base["missing"]["informative"]])\n    f0 = base["fit"]')
 current=(ROOT/"core/mirt_advanced.py").read_text()
 assert current.split("\ndef fit_gpcm_high_precision(")[0]==before
