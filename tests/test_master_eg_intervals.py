"""Reuse fixed completed confirmation draws; no resampling or R."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.parametrize("cell",range(4))
def test_registered_interval_actual_completed_draw_and_refusals(cell):
 from core.equating_intervals import intervals
 p=ROOT/"validation-output/master/eg_confirmation";meta=json.loads((p/"RAW_MANIFEST.json").read_text())["cells"][cell];z=np.load(p/meta["path"])
 fx,fy=z["fx"][0],z["fy"][0];r=intervals(fx,fy,meta["fixture"],independent_population=True)
 np.testing.assert_allclose(r["lower"],z["point"][0]-1.959963984540054*z["SEE"][0],rtol=0,atol=1e-12)
 np.testing.assert_allclose(r["upper"],z["point"][0]+1.959963984540054*z["SEE"][0],rtol=0,atol=1e-12)
 with pytest.raises(ValueError):intervals(fx,fy,meta["fixture"])
 with pytest.raises(ValueError):intervals(fx,fy[:-1],meta["fixture"],independent_population=True)
 with pytest.raises(ValueError):intervals(fx,fy,"unknown",independent_population=True)
def test_actual_EG_firstclick_all_exports_cache_and_scope():
 from streamlit.testing.v1 import AppTest
 import ui.equating_view as V
 at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120);at.session_state["nav_page"]="Test Eşitleme: KTK";at.run()
 at.radio(key="eq_source_ctt").set_value("example").run()
 at.selectbox(key="eq_ctt_type_EG").set_value("linear").run()
 at.selectbox(key="eq_ctt_ci_profile").set_value("ctt_eg").run()
 at.checkbox(key="eq_ctt_ci_assumptions").check().run()
 at.button(key="eq_ctt_run").click().run();assert not at.exception
 entry=at.session_state[V.KEY]["Test Eşitleme: KTK"];r=entry["result"];tab=r["tables"]["Puan dönüşüm tablosu"];b=entry["bundle"]
 assert len(tab)==21 and {"%95 GA alt","%95 GA üst"}<=set(tab)
 assert "GA_popülasyon"in r["meta"]and any("gözlenen puanlardan doğrulanamaz"in w for w in r["warnings"])
 assert not any("GA raporlanmaz"in w for w in r["warnings"])
 book=pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Puan dönüşüm tablosu")
 np.testing.assert_allclose(book[["%95 GA alt","%95 GA üst"]],tab[["%95 GA alt","%95 GA üst"]],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(b["docx"]))as z:assert "%95 GA alt"in z.read("word/document.xml").decode()
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:assert {"sonuclar.csv","sonuclar.xlsx","akademik_rapor.docx","manifest.json"}<=set(z.namelist())
 assert "%95 GA alt".encode()in b["csv"]
 at.run();assert not at.exception and at.session_state[V.KEY]["Test Eşitleme: KTK"]["bundle"]is b
 at.checkbox(key="eq_ctt_ci_assumptions").uncheck().run();assert not at.exception
 assert "Test Eşitleme: KTK"not in at.session_state.get(V.KEY,{}) # failed declarations never leave stale CI exports
def test_genuine_declared_EG_numerical_replay(tmp_path):
 from core import reproducible as cap
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 z=np.load(ROOT/"validation-output/master/eg_confirmation/cell0.npz");fx,fy=z["fx"][0],z["fy"][0]
 d=pd.DataFrame({"form":["X"]*300+["Y"]*300,"score":np.r_[np.repeat(np.arange(21),fx),np.repeat(np.arange(26),fy)]})
 rec=cap.Recorder("Test Eşitleme: KTK");token=cap._ACTIVE.set(rec)
 try:r=cap.public_call("ui.equating_view","ctt_compute",d,"EG","linear",None,None,None,20,25,None,ci_profile="ctt_eg",independent_population=True)
 finally:cap._ACTIVE.reset(token)
 assert not rec.errors and len(rec.calls)==1,rec.errors
 manifest=replay_manifest(rec);assert not manifest["unsupported"]
 code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/validation/global_output_closure/MASTER_EG_COVERAGE_EVIDENCE.json"in z.namelist();z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nresults[0]['tables']['Puan dönüşüm tablosu'].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-2000:]
 np.testing.assert_allclose(pd.read_csv(tmp_path/"actual.csv")[["%95 GA alt","%95 GA üst"]],r["tables"]["Puan dönüşüm tablosu"][["%95 GA alt","%95 GA üst"]],rtol=0,atol=1e-8)
