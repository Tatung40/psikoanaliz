"""One genuine Rasch first-click/replay; cached evidence reused elsewhere."""
import io,json
from pathlib import Path
import numpy as np,pandas as pd,pytest
from validation.global_output_batch6.production_contract import _mirt_replay
ROOT=Path(__file__).resolve().parents[2]
@pytest.mark.parametrize("name",("Rasch",))
def test_first_click_actual_exports_replay_no_refit(name,tmp_path,monkeypatch):
 import zipfile
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from core.reproducible import recorded
 from docx import Document
 import ui.irt_multidim_view as view
 archive=json.loads((ROOT/"validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"];x=pd.read_csv(io.StringIO(archive[name+"/data.csv"]));items=list(x);frame=x.copy()if name in("2PL","Rasch")else x+1
 ids=[f"Batch8P{i:04}"for i in range(len(x))];frame.insert(0,"PersonID",ids);calls=[];real=view.fit
 @wraps(recorded(real),updated=())
 def observed(*a,**kw):calls.append(name);return real(*a,**kw)
 monkeypatch.setattr(view,"fit",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=360);page="Çok Boyutlu MTK (MIRT)"
 state=dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,is_dichotomous=name in("Rasch","2PL"),nav_page=page,md_model=name,md_id="PersonID",md_dims=3,md_corr="Tümü",md_quad_3=15,md_iter=1000,md_tol=1e-7)
 for k,v in state.items():app.session_state[k]=v
 app.run();app.button(key="md_run").click().run();assert not app.exception,[e.value for e in app.exception]
 saved=app.session_state[view.KEY];result=saved["result"]
 target=ROOT/"validation-output/batch8-software";target.mkdir(parents=True,exist_ok=True)
 (target/f"COLD_{name}.json").write_text(json.dumps(dict(metadata=result["metadata"],fit=saved["outcome"]["fit"].to_dict(include_standard_errors=False),settings=saved["outcome"]["settings"]),default=str))
 assert calls==[name]
 assert result["metadata"]["Inferential_status"]=="WITHHELD"and result["tables"]["EAP"].ID.tolist()==ids
 available="Joint_parameter_SD"in result["tables"]
 if not available:
  # A converged EM stop is not the prospectively required stationarity gate.
  assert name=="Rasch"and result["metadata"]["Converged"]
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
