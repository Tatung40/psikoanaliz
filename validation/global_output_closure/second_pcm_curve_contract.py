"""Actual completed full-ML form packets; new outputs only, zero item fits/R."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def packets():
 import core.equating_link_uncertainty as L
 p=L._pcm_proof();out=[]
 for form in("X","Y"):
  q=p["forms"][form]
  packet=dict(schema="psikoanaliz-full-ML-form-1",model="PCM",N=500,J=8,n_categories=4,items=["Item_"+str(i+1)for i in range(8)],center=q["center"],covariance=q["Native_covariance"],estimation="ML",latent_mean=0.,latent_variance=1.,settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61),score_per_person=q["Native_score"],condition=q["Native_condition"],stability=q["Native_stability"],response_sha256=__import__("hashlib").sha256(pd.read_csv(ROOT/"validation-output/master/pcm_link"/form/"data.csv").to_numpy(float).tobytes()).hexdigest(),proof_sha256=__import__("hashlib").sha256((ROOT/L.ASSETS[5]).read_bytes()).hexdigest())
  # This fixture is the archived item-only calibration evidence, never a fabricated fit producer.
  packet["sha256"]=L._digest(packet);out.append(packet)
 return out
@pytest.mark.parametrize("method,key",[("haebara","HB"),("stocking-lord","SL")])
def test_actual_full_cov_R_and_exports_freshprocess_replay_no_itemfit(method,key,tmp_path,monkeypatch):
 import mirt
 from core import reproducible as cap
 from ui import equating_view as UI
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 import core.equating_link_uncertainty as L
 def forbidden(*a,**k):raise AssertionError("No item calibration in linking/presentation/replay")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 rec=cap.Recorder("Test Eşitleme: MTK Bağlantılama (ML belirsizliği)");token=cap._ACTIVE.set(rec)
 try:r=cap.public_call("core.equating_link_uncertainty","link",*map(UI._numeric_packet,packets()),method,independent_forms_declared=True)
 finally:cap._ACTIVE.reset(token)
 assert len(rec.calls)==1 and not rec.errors
 ref=json.loads((ROOT/L.ASSETS[8]).read_text())["methods"][key];t=r["tables"]["Bağlantılama belirsizliği"];C=r["tables"]["AB kovaryansı"][["A","B"]].to_numpy()
 np.testing.assert_allclose(t[["A","B"]].iloc[0],ref["AB"],rtol=0,atol=1e-5)
 assert np.all(abs(t[["SE_A","SE_B"]].iloc[0].to_numpy()-ref["SE"])<=1e-5+.001*np.array(ref["SE"]))
 S=np.array(ref["SE"]);assert np.max(abs(C-ref["covariance"])/np.outer(S,S))<=.001
 assert not any(c.startswith("CI")or c.startswith("p_")for c in t.columns)
 entry=dict(key=method,result=r,bundle=None);UI._exports("PCMcurve"+key,"PCM eğri bağlantılama",entry,"tcc");b=entry["bundle"]
 UI._exports("PCMcurve"+key,"PCM eğri bağlantılama",entry,"tcc");assert entry["bundle"]is b
 cols=["A","B","SE_A","SE_B","Cov_AB"]
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Bağlantılama belirsizliği")[cols],t[cols],atol=1e-12,rtol=0)
 assert b"SE_A"in b["csv"]
 with zipfile.ZipFile(io.BytesIO(b["docx"]))as z:assert "SE_A"in z.read("word/document.xml").decode()
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:assert {"sonuclar.csv","sonuclar.xlsx","akademik_rapor.docx","grafik.png","manifest.json"}<=set(z.namelist())
 manifest=replay_manifest(rec);assert not manifest["unsupported"]
 code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/"+L.ASSETS[8]in z.namelist()and"runtime/"+L.ASSETS[9]in z.namelist();z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text("import mirt\ndef forbidden(*a,**k):raise RuntimeError('no item refit')\nmirt.fit_mirt=forbidden\n"+code+"\nresults[0]['tables']['Bağlantılama belirsizliği'].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-2000:]
 np.testing.assert_allclose(pd.read_csv(tmp_path/"actual.csv")[cols],t[cols],atol=1e-8,rtol=0)
 print("SECOND_PCM_PRODUCTION="+json.dumps(dict(method=method,itemfits=0,R=0,full_covariance=True,replay=True)))
def test_dependent_MAP_tampered_or_failed_reference_refused(monkeypatch):
 import copy,core.equating_link_uncertainty as L
 x,y=packets()
 with pytest.raises(ValueError):L.link(x,y,"haebara")
 for field,value in(("estimation","MAP"),("N",499),("score_per_person",1.01e-5),("stability",.00101),("covariance",np.eye(24).tolist())):
  bad=copy.deepcopy(x);bad[field]=value
  # Original digest intentionally retained: modified packets must never enter the solver.
  with pytest.raises(ValueError):L.link(bad,y,"haebara",independent_forms_declared=True)
 for field,value in(("N",499),("estimation","MAP"),("score_per_person",1.01e-5),("stability",.00101)):
  bad=copy.deepcopy(x);bad[field]=value;bad["sha256"]=L._digest(bad)
  with pytest.raises(ValueError):L.link(bad,y,"haebara",independent_forms_declared=True)
 with pytest.raises(ValueError):L.link(x,x,"stocking-lord",independent_forms_declared=True)
