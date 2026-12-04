"""Actual frozen item information plus one real GRM first-click/replay software acceptance."""
import base64,copy,hashlib,io,json,zlib,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1]
PROOF=ROOT/"validation/global_output_batch3/ITEM_COVARIANCE_EVIDENCE.json"
def evidence():return json.loads(PROOF.read_text())
def original():return json.loads((ROOT/"validation/evidence/r_polytomous.json").read_text())
def test_four_full_joint_information_references_and_no_inference_promotion():
 d=evidence();assert d["passed"]and d["item_calibrations"]==d["Monte_Carlo"]==0
 assert d["protocol_commit"]=="a8c7e0d721906f41341f5117666a0fbe14acb2d2"
 for name,c in d["models"].items():
  assert c["passed"]and all(c["gates"].values())
  assert c["score_per_person"]<=1e-5 and c["standardized_covariance_max"]<=1e-3
  assert c["R"]["center_max"]<=1e-12 and c["R"]["Jacobian_max"]<=1e-8
  assert c["R"]["new_calibrations"]==0
 from core.polytomous_certification import ci_status
 assert ci_status("GRM","thresholds",300,"ML",dict(max_iter=5000,tol=1e-8,n_quadpts=61),"oakes",8,4)=="NOT CERTIFIED"
def archived_information_outcome(name):
 """Genuine archived R coefficient center + actually computed native GH61 information.
 No pretend optimizer or fabricated recording: this is a read-only numerical input adapter.
 """
 from mirt.results.fit_result import FitResult
 case=next(c for c in original()["cases"]if c["model"]==name);params=case["R_parameters"]
 masks={}
 for field,val in params.items():
  ar=np.asarray(val);mask=np.ones(ar.shape,bool)
  if name=="PCM"and field=="discrimination":mask[:]=False
  if name=="NRM":mask[:,0]=False
  masks[field]=mask.tolist()
 model=FitResult.from_dict(dict(model=dict(name=name,n_items=8,n_factors=1,item_names=[f"M{j+1}"for j in range(8)],n_categories=[4]*8,free_parameter_masks=masks),parameters=params,
  log_likelihood=case["logLik"]["R_native"],aic=0,bic=0,n_parameters={"GRM":32,"PCM":24,"GPCM":32,"NRM":48}[name],n_observations=300,converged=False,n_iterations=0)).model
 C=np.asarray(evidence()["models"][name]["native_GH61_covariance"]);s=np.sqrt(np.diag(C));offset=0;se={}
 for field,val in model.parameters.items():
  ar=np.asarray(val);v=np.full(ar.shape,np.nan);mask=np.asarray(masks[field]);n=int(mask.sum())
  v[mask]=s[offset:offset+n];offset+=n;se[field]=v
 assert offset==len(s)
 # Convergence is the actual original R-center gate, never a new Python-fit claim.
 fit=SimpleNamespace(model=model,converged=case["R_converged"],vcov=C,standard_errors=se,se_method="oakes")
 return SimpleNamespace(engine="ARCHIVED_R_CENTER_NATIVE_INFORMATION",model=name,n_persons=300,n_items=8,n_categories=4,estimation="ML",
  solver_settings=dict(max_iter=5000,tol=1e-8,n_quadpts=61),fit=fit)
@pytest.mark.parametrize("name",["GRM","PCM","GPCM","NRM"])
def test_actual_archived_joint_matrices_feed_SE_and_full_covariance_without_CIs(name):
 from core.polytomous_observed_uncertainty import covariance_table
 from core.polytomous_inference import parameter_table,export_bundle
 out=archived_information_outcome(name);items=out.fit.model.item_names
 cov=covariance_table(out,items);assert cov is not None
 table,reason=parameter_table(out,items);assert reason is None and table["SH"].notna().all()
 assert table[["%95 GA alt","%95 GA üst"]].isna().all().all()
 assert table["Bilimsel durum (GA)"].eq("NOT CERTIFIED").all()
 excel,bundle=export_bundle(table,covariance=cov)
 sheets=pd.read_excel(io.BytesIO(excel),sheet_name=None)
 np.testing.assert_allclose(sheets["Gözlenen_kovaryans"].iloc[:,1:],cov.iloc[:,1:],rtol=0,atol=1e-12)
 with zipfile.ZipFile(io.BytesIO(bundle))as z:
  assert "Gözlenen_kovaryans.csv"in z.namelist()
  assert pd.read_csv(z.open("Parametre_SH_GA.csv"))[["%95 GA alt","%95 GA üst"]].isna().all().all()
 # Refuse settings/estimator/convergence mismatch; never transplant this record.
 for key,val in[("n_persons",301),("estimation","MAP"),("n_categories",5)]:
  altered=copy.copy(out);setattr(altered,key,val);assert covariance_table(altered,items)is None
 out.fit.converged=False;assert covariance_table(out,items)is None
def test_new_uncertainty_is_postprocessing_and_evidence_is_in_offline_runtime():
 from core.academic_screen_results import primary
 from core.reproducible import _runtime_assets
 c=dict(module="core.polytomous_observed_uncertainty",function="covariance_table")
 assert not primary(c)
 assert PROOF in _runtime_assets([c])
def test_actual_GRM_first_click_SE_covariance_exports_replay_and_no_refit(tmp_path,monkeypatch):
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from docx import Document
 import ui.irt_python_library_view as view
 from core.reproducible import recorded
 from tests.test_equating_replay_lifecycle import replay
 case=next(c for c in original()["cases"]if c["model"]=="GRM")
 raw=zlib.decompress(base64.b64decode(case["data"]["zlib_base64"]))
 assert hashlib.sha256(raw).hexdigest()==case["data"]["sha256"]
 frame=pd.read_csv(io.BytesIO(raw));calls=[]
 real=view.fit_python_mirt
 @wraps(recorded(real),updated=())
 def observed(*a,**kw):
  calls.append(1);return real(*a,**kw)  # actual existing calibration, not a fake fitted result
 monkeypatch.setattr(view,"fit_python_mirt",observed)
 page="MTK: Python mirt GRM";at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240)
 state=dict(raw_df=frame,scored_df=frame%2,item_cols=list(frame),id_col=None,group_col=None,is_dichotomous=False,nav_page=page,
  python_mirt_solver_advanced_GRM=True,python_mirt_solver_GRM_max_iter=5000,python_mirt_solver_GRM_tol=1e-8,python_mirt_solver_GRM_n_quadpts=61)
 for k,v in state.items():at.session_state[k]=v
 at.run();at.button(key="python_mirt_start_GRM").click().run()
 assert not at.exception,[x.value for x in at.exception]
 assert calls==[1]
 entry=at.session_state["python_mirt_poly_inference"]["GRM"];table=entry["table"];cov=entry["covariance"]
 assert cov is not None,(at.session_state["python_mirt_fit_GRM"]["outcome"].fit.se_method,entry["reason"])
 assert table["SH"].notna().all()and table[["%95 GA alt","%95 GA üst"]].isna().all().all()
 doc=Document(io.BytesIO(at.session_state["_academic_history"][page]["docx"]))
 assert any("SH"in [c.text for c in t.rows[0].cells]for t in doc.tables)
 assert {"academic_word","repro_py","repro_zip","python_mirt_poly_ci_xlsx_GRM"}<={b.key for b in at.get("download_button")}
 rec=at.session_state["_repro_pages"][page];assert not rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit_python_mirt")==1,names
 idx=names.index("parameter_table");ci=names.index("covariance_table")
 tail='import json\njson.dump({"SE":results['+str(idx)+'][0]["SH"].tolist(),"C":results['+str(ci)+'].iloc[:,1:].to_numpy().tolist()},open("actual.json","w"))\n'
 replay(rec,tmp_path,tail)
 actual=json.loads((tmp_path/"actual.json").read_text())
 np.testing.assert_allclose(actual["SE"],table["SH"],rtol=0,atol=1e-8)
 np.testing.assert_allclose(actual["C"],cov.iloc[:,1:],rtol=0,atol=1e-8)
 word=at.session_state["_academic_history"][page]["docx"]
 at.run();assert not at.exception and calls==[1]
 assert at.session_state["_academic_history"][page]["docx"]is word
