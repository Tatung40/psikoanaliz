"""Reuse completed frequency cases; no new simulation, R or item fits."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def row(N):
 for p in sorted((ROOT/"validation-output/frequency_confirmation").glob("worker*.jsonl")):
  with p.open()as f:
   for line in f:
    r=json.loads(line)
    if r["N"]==N:return r
 raise AssertionError("Completed frequency case missing")
def data(N):
 a=np.asarray(row(N)["SG"],int);i,j=np.indices(a.shape)
 return pd.DataFrame({"x":np.repeat(i.ravel(),a.ravel()),"y":np.repeat(j.ravel(),a.ravel())})
@pytest.mark.parametrize("kind,N",[("linear",300),("linear",1000),("equipercentile",1000)])
def test_completed_no_recomputation(kind,N,monkeypatch):
 from core.frequency_qualified_intervals import _intervals
 import core.equating_shared_uncertainty as S
 monkeypatch.setattr(S,"bootstrap_frequency_see",lambda *a,**kw:pytest.fail("No archived bootstrap repeat"))
 r=row(N);q=r["profiles"]["SG_"+kind];z=_intervals(r["SG"],kind,q["point"],{"SEE":q["SEE"],"reps":64},declared=True)
 for label,sign in(("lower",-1),("upper",1)):np.testing.assert_allclose(z[label],np.asarray(q["point"])+sign*1.959963984540054*np.asarray(q["SEE"]),atol=1e-12,rtol=0)
def test_scope_source_and_declaration_guards(monkeypatch):
 import core.frequency_qualified_intervals as Q
 a=np.asarray(row(300)["SG"])
 with pytest.raises(ValueError):Q.compute(a,"linear",seed=1)
 for kind,N in(("equipercentile",300),("linear",301),("other",1000)):
  with pytest.raises(ValueError):Q._proof(kind,N)
 for b in(a[:7],a+.1,a*-1):
  with pytest.raises(ValueError):Q.compute(b,"linear",declared=True,seed=1)
 with pytest.raises(ValueError):Q.compute(a,"linear",declared=True)
 monkeypatch.setitem(Q.KERNEL_BLOBS,"core/equating_ctt.py","0"*40)
 with pytest.raises(ValueError):Q._proof("linear",300)
def test_firstclick_exports_and_no_duplicate_bootstrap(monkeypatch):
 import ui.equating_view as V
 import core.equating_shared_uncertainty as S
 from streamlit.testing.v1 import AppTest
 from ui import equating_screen as screen
 d=data(300);calls=[];original=S.bootstrap_frequency_see;source=screen._example
 def counted(*a,**kw):calls.append(1);return original(*a,**kw)
 def selected(*a,**kw):return d.to_csv(index=False).encode() if a[0]=="ctt_sg.csv"else source(*a,**kw)
 monkeypatch.setattr(S,"bootstrap_frequency_see",counted);monkeypatch.setattr(screen,"_example",selected)
 at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120);at.session_state["nav_page"]="Test Eşitleme: KTK";at.run()
 at.radio(key="eq_source_ctt").set_value("example").run()
 at.selectbox(key="eq_ctt_design").set_value("Tek grup (SG)").run()
 at.selectbox(key="eq_ctt_type_SG").set_value("linear").run()
 at.checkbox(key="eq_frequency_profile").check().run();at.checkbox(key="eq_frequency_population").check().run()
 at.button(key="eq_ctt_run").click().run();assert not at.exception
 entry=at.session_state[V.KEY]["Test Eşitleme: KTK"];b=entry["bundle"];r=entry["result"];t=r["tables"]["Puan dönüşüm tablosu"]
 assert len(calls)==1 and len(t)==8 and {"%95 GA alt","%95 GA üst"}<=set(t)
 assert r["meta"]["GA_N"]==300 and any("örneklemden doğrulanamaz"in w for w in r["warnings"])
 assert not any("GA kapsaması doğrulanmadı"in w for w in r["warnings"])
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Puan dönüşüm tablosu")[["%95 GA alt","%95 GA üst"]],t[["%95 GA alt","%95 GA üst"]],rtol=0,atol=1e-12)
 assert "%95 GA alt".encode()in b["csv"]
 with zipfile.ZipFile(io.BytesIO(b["docx"]))as z:assert "%95 GA alt"in z.read("word/document.xml").decode()
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:assert {"sonuclar.csv","sonuclar.xlsx","akademik_rapor.docx","manifest.json","bootstrap_frekanslari.json"}<=set(z.namelist())
 at.run();assert not at.exception and len(calls)==1 and at.session_state[V.KEY]["Test Eşitleme: KTK"]["bundle"]is b
 at.checkbox(key="eq_frequency_population").uncheck().run();assert not at.exception
 assert "Test Eşitleme: KTK"not in at.session_state.get(V.KEY,{})
 print("FREQUENCY_SOFTWARE="+json.dumps(dict(firstclick_bootstrap_calls=len(calls),new_item_fits=0)))
def test_fresh_process_numerical_replay(tmp_path):
 from core import reproducible as cap
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 d=data(1000);rec=cap.Recorder("Test Eşitleme: KTK");token=cap._ACTIVE.set(rec)
 try:r=cap.public_call("ui.equating_view","ctt_compute",d,"SG","equipercentile",None,None,None,7,7,None,frequency_profile=True,frequency_population=True,frequency_seed=2026120758)
 finally:cap._ACTIVE.reset(token)
 assert not rec.errors,rec.errors
 manifest=replay_manifest(rec);assert not manifest["unsupported"];code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/validation/global_output_closure/MASTER_FREQUENCY_CONFIRMATION_EVIDENCE.json"in z.namelist();z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nresults[0]['tables']['Puan dönüşüm tablosu'].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-3000:]
 cols=["y_eşdeğeri","SEE (bootstrap, 64)","%95 GA alt","%95 GA üst"]
 np.testing.assert_allclose(pd.read_csv(tmp_path/"actual.csv")[cols],r["tables"]["Puan dönüşüm tablosu"][cols],atol=1e-8,rtol=0)
 print("FREQUENCY_REPLAY="+json.dumps(dict(fresh_process=True,actual_numeric_replay=True,tolerance=1e-8,new_item_fits=0)))
