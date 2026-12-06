"""Independent retained-point gates, first-click exports and real fresh-process replay; no fit."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1]
def test_actual_four_facet_first_click_outputs_and_replay(tmp_path,monkeypatch):
 from streamlit.testing.v1 import AppTest
 from core import mfrm as M
 from ui.mfrm_archived_view import exports
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 def nofit(*a,**k):raise AssertionError("Unexpected TAM or mfrmr calibration")
 monkeypatch.setattr(M,"run_tam",nofit)
 script="""import streamlit as st
from core import reproducible as cap
from ui.mfrm_archived_view import render
rec=cap.Recorder("MFRM archived",previous=st.session_state.get("_master_rec"))
token=cap._ACTIVE.set(rec)
try: render()
finally: cap._ACTIVE.reset(token)
st.session_state["_master_rec"]=rec
"""
 app=AppTest.from_string(script,default_timeout=60).run()
 app.checkbox(key="mfrm_archived_mode").check().run()
 app.button(key="mfrm_archived_run").click().run()
 assert not app.exception
 result=app.session_state["mfrm_archived_result"][1];rec=app.session_state["_master_rec"]
 assert result["metadata"]["new_item_fits"]==0
 raw=Path("validation-output/master/mfrm_fixed")
 R=json.loads((raw/"R_INFORMATION.json").read_text());tot=json.loads((raw/"R_TOTALS.json").read_text())
 V=result["tables"]["Joint_covariance"].to_numpy();reference=np.array(R["covariance"]);sd=np.sqrt(np.diag(reference))
 assert np.max(abs(V-reference)/np.outer(sd,sd))<=.001
 people=result["tables"]["Persons"];indices=people.total.to_numpy(int)
 for col,key,tol in (("EAP","EAP",.001),("posterior_SD","SD",1e-5),("WLE","WLE",1e-4),("WLE_expected_Fisher_SE","WLE_SE",1e-4)):
  np.testing.assert_allclose(people[col],np.array(tot[key])[indices],atol=tol,rtol=0)
 probabilities=result["tables"]["Category_probabilities"].probability.to_numpy()
 assert np.max(abs(probabilities-np.asarray(R["probability"]).ravel()))<=1e-10
 files=exports(result)
 assert all(len(files[k])>1000 for k in ("mfrm_archived.docx","mfrm_archived.xlsx","mfrm_archived.zip","category_probabilities.png"))
 word=zipfile.ZipFile(io.BytesIO(files["mfrm_archived.docx"])).read("word/document.xml").decode()
 assert "WITHHELD"in word and "TAM"in word and "kalibrasyonu değildir"in word
 np.testing.assert_allclose(pd.read_csv(io.BytesIO(files["Parameters.csv"]),index_col=0).curvature_SD,result["tables"]["Parameters"].curvature_SD,atol=1e-12,rtol=0)
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"]
 assert len(manifest["calls"])==1 and manifest["calls"][0]["function"]=="archived_point"
 code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/validation/global_output_closure/MASTER_MFRM_ARCHIVED_EVIDENCE.json"in z.namelist();z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nresults[0]['tables']['Joint_covariance'].to_csv('actual_cov.csv')\nresults[0]['tables']['Persons'].to_csv('actual_people.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-2000:]
 np.testing.assert_allclose(pd.read_csv(tmp_path/"actual_cov.csv",index_col=0),V,atol=1e-8,rtol=0)
 np.testing.assert_allclose(pd.read_csv(tmp_path/"actual_people.csv").select_dtypes("number"),people.select_dtypes("number"),atol=1e-8,rtol=0)
 # Rerun uses the actual session result; no extra point computation.
 import ui.mfrm_archived_view as view
 monkeypatch.setattr(view,"exports",lambda *a,**k:(_ for _ in ()).throw(AssertionError("Unexpected export regeneration")))
 app.run();assert not app.exception
 assert app.session_state["mfrm_archived_result"][1]is result

def test_refuses_unmatched_new_data_and_preserves_TAM_default():
 from core.mfrm_archived import archived_point
 from core import mfrm as M
 data=pd.read_csv(ROOT/"examples/mfrm/four_facet.csv")
 data.loc[0,"score"]=(int(data.loc[0,"score"])+1)%4
 with pytest.raises(ValueError,match="exact complete"):archived_point(data)
 assert M.SUPPORTED_EXTRA_FACETS==0
