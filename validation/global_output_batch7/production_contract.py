"""Shared cached-center acceptance + two genuine first-click/replays, no R."""
import io,json
from pathlib import Path
import numpy as np,pandas as pd,pytest
from tests.test_global_output_batch7 import proof,raw,NAMES
from validation.global_output_batch6.production_contract import _mirt_replay
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_batch7"
def current_record(name):
 p=ROOT/"validation/global_output_batch8/EVIDENCE.json"
 return json.loads(p.read_text())["models"][name] if name=="Rasch"and p.is_file()else proof()["models"][name]
def current_raw(name,file):
 if name=="Rasch"and current_record(name)["passed"]:
  from tests.test_global_output_batch8 import raw as recovered
  return recovered(name,file)
 return raw(name,file)
PASSING=tuple(n for n in NAMES if current_record(n)["passed"])
FIRST=tuple(next((n for n in group if n in PASSING),None)for group in(("2PL","Rasch"),("PCM","GPCM","GRM")))
FIRST=tuple(n for n in FIRST if n is not None)
def archived(name):
 from mirt.results.fit_result import FitResult
 archive=json.loads((ROOT/"validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"]
 cfg=json.loads(archive[name+"/settings.json"]);fit=FitResult.from_dict(json.loads(raw(name,"reference_center_fit.json")));x=pd.read_csv(io.StringIO(archive[name+"/data.csv"]))
 return dict(model=name,fit=fit,coded=x,labels=tuple(cfg["category_labels"]),pattern=np.asarray(cfg["pattern"],bool),covariance=np.asarray(fit.latent_covariance),settings={k:cfg[k]for k in("n_quadpts","max_iter","tol")},correlated="full",exploratory=False,syntax=cfg["syntax"])
@pytest.mark.parametrize("name",NAMES)
def test_cached_actual_adapter_all_joint_coordinates_and_no_refit(name,monkeypatch):
 from core.irt_mirt_3d_information import enrich
 import validation.global_output_batch7.joint_kernel as kernel
 out=archived(name);before={k:np.asarray(v).copy()for k,v in out["fit"].model.parameters.items()};result=enrich(out,dict(metadata={},tables={}))
 if name not in PASSING:
  assert "Joint_parameter_SD"not in result["tables"];return
 assert"Joint_parameter_SD"in result["tables"],result["metadata"]
 R=np.asarray(json.loads(current_raw(name,"R_INFORMATION.json"))["covariance"]);P=result["tables"]["Joint_parameter_covariance"].iloc[:,1:].to_numpy(float);s=np.sqrt(np.diag(R));assert np.max(abs(P-R)/(s[:,None]*s[None,:]))<=.001
 assert result["tables"]["Joint_parameter_SD"].Parametre.iloc[-3:].tolist()==["rho12","rho13","rho23"]
 assert P.shape==R.shape and np.any(abs(P[:-3,-3:])>0)
 for k,a in before.items():np.testing.assert_array_equal(a,out["fit"].model.parameters[k])
 # Real shared exporter on computed reference-center tables; no item fit for presentation.
 import zipfile
 from reports.irt_multidim_report import downloads
 exported={"metadata":dict(result["metadata"],Model=name,N=350,Dimensions=3,Converged=True,Inferential_status="WITHHELD",Limitations=result["metadata"]["Joint_information_note"]),"tables":dict(result["tables"])}
 exported["tables"]["Parameters"]=result["tables"]["Joint_parameter_SD"][["Parametre","Kestirim"]].copy()
 b=downloads(exported);tab=result["tables"]["Joint_parameter_SD"]
 sheet=pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Joint_parameter_SD");np.testing.assert_allclose(sheet["Ortak eğrilik SS"],tab["Ortak eğrilik SS"],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:
  sheet=pd.read_csv(z.open("Joint_parameter_SD.csv"));np.testing.assert_allclose(sheet["Ortak eğrilik SS"],tab["Ortak eğrilik SS"],atol=1e-12,rtol=0)
  matrix=pd.read_csv(z.open("Joint_parameter_covariance.csv"));np.testing.assert_allclose(matrix[list(result["tables"]["Joint_parameter_covariance"].columns[1:])],P,atol=1e-12,rtol=0)
  assert json.loads(z.read("metadata.json"))["Inferential_status"]=="WITHHELD"
 def forbidden(*a,**kw):raise AssertionError("Unchanged information must reuse cache")
 monkeypatch.setattr(kernel,"hessian",forbidden)
 assert enrich(out,result)["tables"]["Joint_parameter_SD"]is result["tables"]["Joint_parameter_SD"]
 out["coded"]=out["coded"].iloc[:-1]
 assert "Joint_parameter_SD"not in enrich(out,result)["tables"]
@pytest.mark.parametrize("name",FIRST)
def test_first_click_actual_exports_replay_no_refit(name,tmp_path,monkeypatch):
 import zipfile
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from core.reproducible import recorded
 from docx import Document
 import ui.irt_multidim_view as view
 archive=json.loads((ROOT/"validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"];x=pd.read_csv(io.StringIO(archive[name+"/data.csv"]));items=list(x);frame=x.copy()if name in("2PL","Rasch")else x+1
 ids=[f"Batch7P{i:04}"for i in range(len(x))];frame.insert(0,"PersonID",ids);calls=[];real=view.fit
 @wraps(recorded(real),updated=())
 def observed(*a,**kw):calls.append(name);return real(*a,**kw)
 monkeypatch.setattr(view,"fit",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=360);page="Çok Boyutlu MTK (MIRT)"
 state=dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,is_dichotomous=name in("Rasch","2PL"),nav_page=page,md_model=name,md_id="PersonID",md_dims=3,md_corr="Tümü",md_quad_3=15,md_iter=1000,md_tol=1e-7)
 for k,v in state.items():app.session_state[k]=v
 app.run();app.button(key="md_run").click().run();assert not app.exception,[e.value for e in app.exception]
 saved=app.session_state[view.KEY];result=saved["result"]
 target=ROOT/"validation-output/batch7-software";target.mkdir(parents=True,exist_ok=True)
 (target/f"COLD_{name}.json").write_text(json.dumps(dict(metadata=result["metadata"],fit=saved["outcome"]["fit"].to_dict(include_standard_errors=False),settings=saved["outcome"]["settings"]),default=str))
 assert calls==[name]
 assert result["metadata"]["Inferential_status"]=="WITHHELD"and result["tables"]["EAP"].ID.tolist()==ids
 available="Joint_parameter_SD"in result["tables"]
 if not available:
  # A converged EM stop is not the prospectively required stationarity gate.
  assert name=="2PL"and result["metadata"]["Converged"]
  assert result["metadata"]["Joint_information_refusal"]=="Full joint stationarity/likelihood gate failed"
  assert result["metadata"]["Joint_information_score_per_person"]>1e-5
  assert result["metadata"]["Joint_information_likelihood_identity"]<=1e-6
  assert "Joint_parameter_covariance"not in result["tables"]
 table_name="Joint_parameter_SD"if available else"Parameters"
 tab=result["tables"][table_name];numeric=list(tab.select_dtypes(include="number").columns);expected=tab[numeric].to_numpy(float);exports=saved["bundle"]
 cov=result["tables"].get("Joint_parameter_covariance")
 (target/f"ACCEPTANCE_{name}.json").write_text(json.dumps(dict(model=name,first_click=True,item_fit_calls=1,uncertainty_available=available,score_per_person=result["metadata"].get("Joint_information_score_per_person"),replay_pending=True)))

 book=pd.read_excel(io.BytesIO(exports["xlsx"]),sheet_name=table_name);np.testing.assert_allclose(book[numeric],expected,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(exports["zip"]))as z:
  data=pd.read_csv(z.open(table_name+".csv"));np.testing.assert_allclose(data[numeric],expected,atol=1e-12,rtol=0)
  if available:
   data=pd.read_csv(z.open("Joint_parameter_covariance.csv"));np.testing.assert_allclose(data[list(cov.columns[1:])],cov.iloc[:,1:],atol=1e-12,rtol=0)
  else:assert "Joint_parameter_SD.csv"not in z.namelist()and"Joint_parameter_covariance.csv"not in z.namelist()
 word=app.session_state["_academic_history"][page]["docx"];doc=Document(io.BytesIO(word))
 assert any(set(numeric)<={cell.text for cell in t.rows[0].cells}for t in doc.tables)
 if not available:assert not any("Ortak eğrilik SS"in[cell.text for cell in t.rows[0].cells]for t in doc.tables)
 assert {"academic_word","repro_py","repro_zip"}<={b.key for b in app.get("download_button")}
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("fit")==1;idx=next(i for i in reversed(range(len(names)))if names[i]in("decorate_native","refresh_policy"))
 tail='import json\nr=results['+str(idx)+']\n'
 if not available:tail+='assert "Joint_parameter_SD"not in r["tables"]\nassert r["metadata"]["Joint_information_score_per_person"]>1e-5\n'
 tail+='json.dump(r["tables"]['+repr(table_name)+'].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\n'
 _mirt_replay(rec,tmp_path,tail,name)
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),expected,atol=1e-8,rtol=0)
 (target/f"ACCEPTANCE_{name}.json").write_text(json.dumps(dict(model=name,first_click=True,item_fit_calls=1,uncertainty_available=available,score_per_person=result["metadata"].get("Joint_information_score_per_person"),numerical_replay=True)))
 app.run();assert not app.exception and calls==[name]and app.session_state["_academic_history"][page]["docx"]is word
 app.selectbox(key="md_plot_item").select(items[1]).run();assert not app.exception and calls==[name]and app.session_state["_academic_history"][page]["docx"]is not word
 assert not app.session_state["_repro_pages"][page].errors

def test_preserved_cold_2PL_stationarity_gate_refuses_without_refitting():
 from mirt.results.fit_result import FitResult
 from core.irt_mirt_3d_information import enrich
 cold=json.loads((HERE/"COLD_2PL_REFUSAL.json").read_text());out=archived("2PL")
 out["fit"]=FitResult.from_dict(cold["fit"]);out["covariance"]=np.asarray(cold["fit"]["latent_covariance"])
 result=enrich(out,dict(metadata={"Inferential_status":"WITHHELD"},tables={}))
 assert "Joint_parameter_SD"not in result["tables"]and"Joint_parameter_covariance"not in result["tables"]
 assert result["metadata"]["Joint_information_refusal"]=="Full joint stationarity/likelihood gate failed"
 assert result["metadata"]["Joint_information_score_per_person"]>1e-5
 assert result["metadata"]["Joint_information_likelihood_identity"]<=1e-6
