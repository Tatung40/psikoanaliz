"""Actual archived-reference adapters and genuine first-click producers, no R."""
import base64,hashlib,io,json,zlib,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/mega_scientific_closure"
NAMES=("Rasch_2","2PL_2_cached","PCM_2","GPCM_2","GRM_2","NRM_2","Rasch_3","2PL_3","PCM_3","GPCM_3","GRM_3")
def raw(group,file):
 a=json.loads((HERE/(group+".json")).read_text());r=a["files"][("2PL/"+file)if group=="B_PILOT_RAW"else file];b=zlib.decompress(base64.b64decode(r["zlib_base64"]));assert hashlib.sha256(b).hexdigest()==r["sha256"];return b
def archived(key):
 from mirt.results.fit_result import FitResult
 from validation.mega_scientific_closure.information import engine
 from validation.mega_scientific_closure.joint_kernel import apply_parameters,covariance,pairs
 name,q=key.split("_")[:2];q=int(q)
 if key=="2PL_2_cached":
  archive=json.loads((ROOT/"validation/mirt_missing/EVIDENCE.json").read_text())["files"];prefix="M2PL_MCAR/"
  cfg=json.loads(archive[prefix+"settings.json"]);x=pd.read_csv(io.StringIO(archive[prefix+"data.csv"]));P=json.loads(raw("B_PILOT_RAW","Python.json"));meta=json.loads(archive[prefix+"fit/metadata.json"])
  # A transparent fixed R evaluation object, not a fabricated item-calibration producer.
  fit=FitResult.from_dict(json.loads(raw("B_RAW_Rasch_2","NATIVE_COLD.json")))
  fit.n_parameters=len(P["center"])
 else:
  group="B_RAW_"+key;cfg=json.loads(raw(group,"settings.json"));mask=np.asarray(json.loads(raw(group,"MASK.json"))["mask"],bool)
  archive=json.loads((ROOT/f"validation/mirt_cfa_phase{q-1}/EVIDENCE.json").read_text())["files"]
  x=pd.read_csv(io.StringIO(archive[name+"/data.csv"])).astype(float).mask(mask);P=json.loads(raw(group,"Python.json"));meta=json.loads(raw(group,"metadata.json"))
  fit=FitResult.from_dict(json.loads(raw(group,"NATIVE_COLD.json")))
 C=2 if name in("Rasch","2PL")else cfg["n_categories"];pattern=np.asarray(cfg["pattern"],bool)
 fit.model=engine(name,pattern,C);apply_parameters(fit.model,name,pattern,np.asarray(P["center"]));fit.latent_covariance=np.asarray(meta["covariance"]);fit.log_likelihood=float(meta["logLik"]);fit.converged=bool(meta["converged"])
 return dict(model=name,fit=fit,coded=x.fillna(-1).astype(int),labels=tuple(str(k)for k in range(C)),pattern=pattern,covariance=np.asarray(meta["covariance"]),settings={k:cfg[k]for k in("n_quadpts","max_iter","tol")},correlated="full"if q==3 else True,exploratory=False,syntax=cfg["syntax"],missing=dict(original=x.copy(),mask=x.isna(),informative=~x.isna().all(1).to_numpy()))
@pytest.mark.parametrize("key",NAMES)
def test_masked_actual_reference_adapter_exports_cache(key,monkeypatch):
 from core.irt_masked_joint_information import enrich
 import validation.mega_scientific_closure.information as kernel
 from reports.irt_multidim_report import downloads
 out=archived(key);before={k:np.asarray(v).copy()for k,v in out["fit"].model.parameters.items()};result=enrich(out,dict(metadata={"Inferential_status":"WITHHELD"},tables={}))
 assert "Joint_parameter_SD"in result["tables"],result["metadata"]
 source="B_PILOT_RAW"if key=="2PL_2_cached"else"B_RAW_"+key;R=json.loads(raw(source,"R_INFORMATION.json"));P=result["tables"]["Joint_parameter_covariance"].iloc[:,1:].to_numpy(float);V=np.asarray(R["covariance"]);s=np.sqrt(np.diag(V))
 assert P.shape==V.shape and np.max(abs(P-V)/(s[:,None]*s[None,:]))<=.001
 assert np.all(abs(np.sqrt(np.diag(P))-s)<=1e-5+.001*abs(s))
 r=out["fit"].model.n_factors*(out["fit"].model.n_factors-1)//2
 assert np.any(abs(P[:-r,-r:])>0)
 for k,v in before.items():np.testing.assert_array_equal(v,out["fit"].model.parameters[k])
 result["tables"]["Parameters"]=result["tables"]["Joint_parameter_SD"][["Parametre","Kestirim"]]
 result["metadata"].update(Model=out["model"],N=len(out["coded"]),Dimensions=out["fit"].model.n_factors,Converged=True,Limitations=result["metadata"]["Joint_information_note"])
 matrix_columns=list(result["tables"]["Joint_parameter_covariance"].columns[1:]);b=downloads(result);tab=result["tables"]["Joint_parameter_SD"];book=pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Joint_parameter_SD");np.testing.assert_allclose(book["Ortak eğrilik SS"],tab["Ortak eğrilik SS"],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:np.testing.assert_allclose(pd.read_csv(z.open("Joint_parameter_covariance.csv"))[matrix_columns],P,atol=1e-12,rtol=0)
 def forbidden(*a,**kw):raise AssertionError("Unchanged result must reuse information cache")
 monkeypatch.setattr(kernel,"evaluate",forbidden)
 assert enrich(out,result)["tables"]["Joint_parameter_SD"]is result["tables"]["Joint_parameter_SD"]
 out["settings"]=dict(out["settings"],n_quadpts=11)
 assert "Joint_parameter_SD"not in enrich(out,result)["tables"]
@pytest.mark.parametrize("name",("SG_linear","SG_equipercentile","EG_equipercentile","kernel_SG","kernel_NEAT"))
def test_actual_production_SEE_against_saved_R(name):
 from core.equating_shared_uncertainty import bootstrap_frequency_see,joint_kernel_see
 R=json.loads(raw("A_RAW",name+".json"))
 if name.startswith("kernel"):
  d="SG"if name=="kernel_SG"else"NEAT_CE";got=joint_kernel_see(d,R["P"],R["Q"])["SEE"];ref=np.asarray(R["SEE"]);assert np.all(abs(got-ref)<=1e-6+1e-5*abs(ref))
 else:
  got=bootstrap_frequency_see(R["design"],R["type"],fx=R["fx"],fy=R["fy"],xy=R["P"],draws=R["draws"])["SEE"];np.testing.assert_allclose(got,R["SEE"],atol=1e-9,rtol=0)
def test_first_click_SG_bootstrap_exports_and_numerical_replay(tmp_path):
 from streamlit.testing.v1 import AppTest
 from tests.test_equating_replay_lifecycle import replay
 from docx import Document
 import ui.equating_view as V
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120);page="Test Eşitleme: KTK"
 for k,v in dict(nav_page=page,eq_source_ctt="example",eq_ctt_design="Tek grup (SG)",eq_ctt_type_SG="linear").items():app.session_state[k]=v
 app.run();app.button(key="eq_ctt_run").click().run();assert not app.exception,[e.value for e in app.exception]
 entry=app.session_state[V.KEY][page];tab=entry["result"]["tables"]["Puan dönüşüm tablosu"];col="SEE (bootstrap, 64)";assert col in tab and np.isfinite(tab[col]).all()
 b=entry["bundle"];np.testing.assert_allclose(pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Puan dönüşüm tablosu")[col],tab[col],atol=1e-12,rtol=0)
 doc=Document(io.BytesIO(b["docx"]));assert any(col==c.text for t in doc.tables for row in t.rows for c in row.cells)
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:
  draws=json.loads(z.read("bootstrap_frekanslari.json"));assert len(draws["draws"])==64
  assert z.read("sonuclar.csv")==b["csv"]
 assert {"eq_dl_Test Eşitleme: KTK_docx","repro_py","repro_zip"}<={x.key for x in app.get("download_button")}
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 calls=[c["function"]for c in rec.calls];assert calls.count("bootstrap_frequency_see")==1
 idx=calls.index("bootstrap_frequency_see");replay(rec,tmp_path,'import json\njson.dump(results['+str(idx)+']["SEE"].tolist(),open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab[col],atol=1e-12,rtol=0)
 app.run();assert not app.exception and app.session_state[V.KEY][page]["bundle"]["docx"]is b["docx"]
@pytest.mark.parametrize("name",("Rasch","PCM"))
def test_first_click_partial_MIRT_exports_and_replay(name,tmp_path,monkeypatch):
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from core.reproducible import recorded
 from validation.global_output_batch6.production_contract import _mirt_replay
 from docx import Document
 import ui.irt_multidim_view as V
 saved=archived(name+"_2");frame=saved["missing"]["original"].copy();items=list(frame);ids=[f"MegaP{i:04}"for i in range(len(frame))]
 if name=="PCM":frame=frame+1
 frame.insert(0,"PersonID",ids);calls=[];actual=V.fit
 @wraps(recorded(actual),updated=())
 def seen(*a,**kw):calls.append(name);return actual(*a,**kw)
 monkeypatch.setattr(V,"fit",seen);app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=360);page="Çok Boyutlu MTK (MIRT)"
 state=dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,is_dichotomous=name=="Rasch",nav_page=page,md_model=name,md_id="PersonID",md_dims=2,md_corr="Yalnız F1–F2",md_quad_2=15,md_iter=1000,md_tol=1e-7,md_pattern_15_2_False={"edited_rows":{7:{"F1":0,"F2":1}},"added_rows":[],"deleted_rows":[]})
 for k,v in state.items():app.session_state[k]=v
 app.run();app.button(key="md_run").click().run();assert not app.exception,[e.value for e in app.exception]
 entry=app.session_state[V.KEY];result=entry["result"];assert calls==[name]and result["tables"]["EAP"].ID.tolist()==ids
 assert np.array_equal(entry["outcome"]["missing"]["mask"],saved["missing"]["mask"])
 assert result["metadata"]["Inferential_status"]=="WITHHELD"
 available="Joint_parameter_SD"in result["tables"]
 if not available:
  assert result["metadata"]["Joint_information_refusal"]=="Observed-data joint stationarity/information gate failed"
  assert result["metadata"]["Joint_information_score_per_person"]>1e-5
 key="Joint_parameter_SD"if available else"Parameters";tab=result["tables"][key];numeric=list(tab.select_dtypes(include="number"));expected=tab[numeric].to_numpy();b=entry["bundle"]
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name=key)[numeric],expected,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:np.testing.assert_allclose(pd.read_csv(z.open(key+".csv"))[numeric],expected,atol=1e-12,rtol=0)
 word=app.session_state["_academic_history"][page]["docx"];assert any(set(numeric)<={c.text for c in t.rows[0].cells}for t in Document(io.BytesIO(word)).tables)
 assert {"academic_word","repro_py","repro_zip"}<={x.key for x in app.get("download_button")}
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors;names=[c["function"]for c in rec.calls];assert names.count("fit")==1
 idx=next(i for i in reversed(range(len(names)))if names[i]in("decorate_native","refresh_policy"))
 tail='import json\nr=results['+str(idx)+']\njson.dump(r["tables"]['+repr(key)+'].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\n'
 _mirt_replay(rec,tmp_path,tail,name);np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),expected,atol=1e-8,rtol=0)
 app.run();assert not app.exception and calls==[name]and app.session_state["_academic_history"][page]["docx"]is word
 app.selectbox(key="md_plot_item").select(items[1]).run();assert not app.exception and calls==[name]
 assert not app.session_state["_repro_pages"][page].errors
