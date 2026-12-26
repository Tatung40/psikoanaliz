"""GPCM-only new production acceptance; real first click/replay, frozen independent matrices."""
import io,json,zipfile,copy
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def archived():
 from mirt.results.fit_result import FitResult
 from core.irt_python_mirt_adapter import PythonMirtResult
 from core.irt_b14 import prepare_polytomous
 from validation.mega_scientific_closure.scalar_contract import u_raw
 proof=json.loads((HERE/"GPCM_INFORMATION.json").read_text())["models"]["partial_GPCM_ML"]
 cfg=json.loads(u_raw("partial_GPCM_ML","CONFIG.json"));fit=FitResult.from_dict(proof["archived_fit"])
 # Genuine saved optimization endpoint; derive its AIC/BIC/total iteration metadata, no numerical refit.
 fit.aic=-2*fit.log_likelihood+2*fit.n_parameters;fit.bic=-2*fit.log_likelihood+np.log(fit.n_observations)*fit.n_parameters
 fit.n_iterations+=proof["records"]["NATIVE_JOINT_RAW.json"]["iterations"]
 x,_=prepare_polytomous(pd.read_csv(ROOT/cfg["source"]),"GPCM");x=pd.DataFrame(x).reset_index(drop=True).astype(float).mask(np.asarray(cfg["mask"],bool))
 out=PythonMirtResult("python_mirt","GPCM",len(x),x.shape[1],4,fit,estimation="ML",solver_settings=cfg["settings"]);out.masked_profile=cfg
 return x,out,cfg
def test_frozen_full_covariance_actual_R_and_exports_no_fit(monkeypatch):
 import mirt
 import core.irt_gpcm_joint_refinement as joint
 from core.irt_masked_univariate import curvature,observed_EAP
 from core.irt_python_mirt_report import build_report
 from reports.irt_masked_report import exports
 def forbidden(*a,**k):raise AssertionError("Frozen item fit cannot be recalibrated or refined")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden);monkeypatch.setattr(joint,"refine",forbidden)
 x,out,cfg=archived();before=copy.deepcopy(out.fit.to_dict(include_standard_errors=False))
 value=curvature(out,x.to_numpy(),list(x));proof=json.loads((HERE/"GPCM_INFORMATION.json").read_text())["models"]["partial_GPCM_ML"]["records"]["R_INFORMATION.json"]
 C=value["tables"]["Ortak_Kovaryans"].iloc[:,1:].to_numpy(float);R=np.asarray(proof["covariance"]);rs=np.asarray(proof["SE"])
 assert C.shape==R.shape==(32,32)
 assert np.max(abs(C-R)/(rs[:,None]*rs[None,:]))<=.001
 assert np.all(abs(np.sqrt(np.diag(C))-rs)<=1e-5+.001*abs(rs))
 # Preserve the no-evidence refusal. The new independent reference is
 # required for the additional observed-response EAP output.
 from core import polytomous_observed_uncertainty as evidence
 with monkeypatch.context() as missing:
  missing.setattr(evidence,"REFERENCE",HERE/"unavailable.json")
  people=observed_EAP(out,x.to_numpy(),list(range(len(x))))
  assert people[["Yetenek (θ)","SH (θ)"]].isna().all().all()
  assert people["Belirsizlik türü"].str.contains("WITHHELD").all()
 people=observed_EAP(out,x.to_numpy(),list(range(len(x))))
 assert people["Yöntem"].eq("EAP").all()
 assert np.isfinite(people["Yetenek (θ)"]).all() and (people["Posterior SS (θ)"]>0).all()
 np.testing.assert_array_equal(people["SH (θ)"],people["Posterior SS (θ)"])
 report=build_report(out,model="GPCM",items=list(x),labels=tuple(cfg["labels"]));assert not report.errors,report.errors
 bundle=exports(report,value,x,people,list(range(len(x))))
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(bundle["xlsx"]),sheet_name="Ortak_Kovaryans").iloc[:,1:],C,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(bundle["zip"]))as z:
  np.testing.assert_allclose(pd.read_csv(z.open("Ortak_Kovaryans.csv")).iloc[:,1:],C,atol=1e-12,rtol=0)
  np.testing.assert_array_equal(pd.read_csv(z.open("Eksik_Maskesi.csv")).iloc[:,1:].to_numpy(bool),x.isna())
 assert out.fit.to_dict(include_standard_errors=False)==before
def test_real_GPCM_first_click_downloads_replay_and_no_refit(tmp_path,monkeypatch):
 import mirt
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from tests.test_equating_replay_lifecycle import replay
 from docx import Document
 x,_,cfg=archived();items=list(x);frame=x.copy()+1;ids=[f"ObservedG{i:04}"for i in range(len(x))];frame.insert(0,"PersonID",ids)
 calls=[];real=mirt.fit_mirt
 @wraps(real)
 def observed(*a,**k):calls.append("GPCM");return real(*a,**k)
 monkeypatch.setattr(mirt,"fit_mirt",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=180);page="MTK: Python mirt GPCM"
 for k,v in dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,nav_page=page,is_dichotomous=False).items():app.session_state[k]=v
 app.session_state["python_mirt_solver_advanced_GPCM"]=True
 for k,v in cfg["settings"].items():app.session_state["python_mirt_solver_GPCM_"+k]=v
 app.run();app.button(key="python_mirt_start_GPCM").click().run()
 assert not app.exception,[e.value for e in app.exception];assert calls==["GPCM"]
 saved=app.session_state["python_mirt_fit_GPCM"];out=saved["outcome"];trace=out.masked_profile["joint_refinement"]
 assert saved["global_calibration_profile"]["selection"]=="registered observed-ML joint continuation"
 assert trace["accepted"]and not trace["original_EM_converged"]and trace["iterations"]<=200 and trace["score_per_person"]<=1e-5
 assert out.fit.aic==pytest.approx(-2*out.fit.log_likelihood+2*out.fit.n_parameters,abs=1e-10)
 assert out.fit.n_iterations==trace["original_EM_iterations"]+trace["iterations"]
 value=saved["masked_curvature"]["result"];tab=value["tables"]["Madde_Egrilik_SS"];numeric=list(tab.select_dtypes(include="number"));bundle=saved["masked_exports"]
 assert value["metadata"]["GA_p"]=="WITHHELD"and"aynı olabilirlik"in value["metadata"]["Kestirim_yolu"]
 assert {"masked_export_docx_GPCM","masked_export_xlsx_GPCM","masked_export_zip_GPCM","repro_py","repro_zip"}<={d.key for d in app.get("download_button")}
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(bundle["xlsx"]),sheet_name="Madde_Egrilik_SS")[numeric],tab[numeric],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(bundle["zip"]))as z:
  person=pd.read_csv(z.open("Kisi_Yetenekleri.csv"));assert person.Birey.tolist()==ids
  assert person["Yöntem"].eq("EAP").all()
  assert np.isfinite(person["Yetenek (θ)"]).all() and (person["Posterior SS (θ)"]>0).all()
  np.testing.assert_array_equal(person["SH (θ)"],person["Posterior SS (θ)"])
  np.testing.assert_array_equal(pd.read_csv(z.open("Eksik_Maskesi.csv")).iloc[:,1:].to_numpy(bool),x.isna())
 doc=Document(io.BytesIO(bundle["docx"]));assert any("Parametre"in[c.text for c in t.rows[0].cells]for t in doc.tables)
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit_partial")==1;idx=names.index("curvature")
 fit_idx=names.index("fit_partial")
 tail='import json\njson.dump(results['+str(idx)+']["tables"]["Madde_Egrilik_SS"].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\njson.dump(results['+str(fit_idx)+'].masked_profile["joint_refinement"],open("replay_trace.json","w"))\n'
 replay(rec,tmp_path,tail)
 actual_trace=json.loads((tmp_path/"replay_trace.json").read_text());assert actual_trace["accepted"]and actual_trace["optimizer_calls"]==1
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab[numeric],atol=1e-8,rtol=0)
 app.run();assert not app.exception and calls==["GPCM"]and app.session_state["python_mirt_fit_GPCM"]["masked_exports"]["docx"]is bundle["docx"]
 app.radio(key="python_mirt_person_method_GPCM").set_value("WLE").run()
 assert not app.exception and calls==["GPCM"]
 assert not app.session_state["_repro_pages"][page].errors
def test_scope_and_actual_stationarity_fail_closed():
 from core.irt_masked_univariate import _profile,SETTINGS,curvature
 for model,est,shape,C in(("GPCM","MAP",(500,8),4),("GPCM","ML",(499,8),4),("GPCM","ML",(500,8),5),("3PL","MAP",(2999,12),None)):
  with pytest.raises(ValueError):_profile(model,False,est,shape,SETTINGS,C)
 x,out,_=archived();p=out.fit.model.parameters;bad=np.asarray(p["steps"]).copy();bad[0,0]+=.2
 out.fit.model.set_parameters(discrimination=p["discrimination"],steps=bad)
 with pytest.raises(ValueError):curvature(out,x.to_numpy(),list(x))
def test_actual_runtime_contains_proofs_and_joint_source():
 from core.reproducible import _runtime_assets
 files={str(p.relative_to(ROOT))for p in _runtime_assets([dict(module="core.irt_masked_univariate",function="fit_partial"),dict(module="core.irt_masked_univariate",function="curvature")])}
 assert {"core/irt_gpcm_joint_refinement.py","validation/mega_scientific_closure_iii/GPCM_INFORMATION.json"}<=files
