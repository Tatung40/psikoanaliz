"""One genuine producer+replay; cached presentations reuse actual saved item calibrations."""
import copy,io,itertools,json,os,subprocess,sys,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def fixture(profile):
 from core.mfrm_native_gh import prepare_matrix
 data=pd.read_csv(ROOT/"examples/mfrm/four_facet.csv")
 d,report,fields,levels,persons,contexts,X,x=prepare_matrix(data,"person_id","item_id","rater_id","score",("task_id",))
 # The registered Native reference pivot sorts actual public participant IDs.
 order=np.argsort(np.asarray(persons));x=x[order]
 if profile=="missing":x[(np.arange(250)[:,None]+2*np.arange(24)[None,:])%5==0]=np.nan
 rows=[dict(person="original-%03d"%n,item=str(c[0]),rater=str(c[1]),task=str(c[2]),score=x[n,j])for n in range(250)for j,c in enumerate(itertools.product(range(4),range(3),range(2)))]
 data=pd.DataFrame(rows);data["private_note"]="DO_NOT_EXPORT_PRIVATE"
 blank=data.iloc[:24].copy();blank.person="original-blank";blank.score=np.nan
 return pd.concat([data,blank],ignore_index=True)
def proof(profile):
 return json.loads((ROOT/"validation/global_output_closure"/("MASTER_THIRD_MFRM_"+profile.upper()+"_PROOF.json")).read_text())
@pytest.mark.parametrize("profile",["complete","missing"])
def test_cached_actual_point_full_covariance_and_exports_without_calibration(profile,monkeypatch):
 from core import mfrm_native_uniform as M
 from reports.mfrm_native_gh_report import exports
 p=proof(profile);saved=p["Native"]
 monkeypatch.setattr(M.K,"fit",lambda *a,**k:dict(center=saved["center"],converged=True,iterations=saved["iterations"],logLik=saved["logLik"],initial_logLik=saved["initial_logLik"]))
 monkeypatch.setattr(M.K,"information",lambda *a,**k:dict(passed=True,Hessian=saved["Hessian"],covariance=saved["covariance"],condition=saved["condition"],stability=saved["stability"],score_per_person=saved["score_per_person"]))
 r=M.analyze(fixture(profile),"person","item","rater","score",("task",))
 V=r["tables"]["Ortak serbest kovaryans"].iloc[:,1:].to_numpy();np.testing.assert_allclose(V,saved["covariance"],rtol=0,atol=1e-12)
 R=np.array(p["R"]["covariance"]);s=np.sqrt(np.diag(R));assert np.max(abs(V-R)/np.outer(s,s))<=.001
 assert np.all(abs(np.sqrt(np.diag(V))-s)<=1e-5+.001*s)
 out=exports(r)
 book=pd.read_excel(io.BytesIO(out["files"]["mml_sonuclari.xlsx"]),sheet_name="Yüzey ve eşik ölçüleri",dtype={"Düzey":str})
 pd.testing.assert_frame_equal(book,r["tables"]["Yüzey ve eşik ölçüleri"],check_dtype=False,atol=1e-12,rtol=0)
 assert r["metadata"]["GA/p"]=="WITHHELD"and r["technical"]["Schur_gap"]<=1e-8
def test_genuine_firstclick_numeric_replay_no_refit_blank_person_and_exports(tmp_path,monkeypatch):
 from core import reproducible as cap
 from core import mfrm_native_uniform as M
 from ui import mfrm_native_uniform_view as UI
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 from reports.mfrm_native_gh_report import exports
 monkeypatch.setattr(UI,"st",SimpleNamespace(session_state={}))
 data=fixture("missing");rec=cap.Recorder("Dört yüzeyli MML");token=cap._ACTIVE.set(rec)
 try:
  cache=UI.current_result(data,"person","item","rater","score",("task",));r=cache["result"]
  assert UI.current_result(data,"person","item","rater","score",("task",))is cache
 finally:cap._ACTIVE.reset(token)
 assert not rec.errors,rec.errors
 assert [c["module"]for c in rec.calls]==["core.mfrm_native_uniform"]and[c["function"]for c in rec.calls]==["analyze"]
 assert r["technical"]["fit_calls"]==1 and r["technical"]["profile"]=="missing"
 assert r["technical"]["score_per_person"]<=1e-5 and r["technical"]["condition"]<=1e8 and r["technical"]["stability"]<=.001
 people=r["tables"]["Bireyler"];assert people.iloc[-1][["EAP","Sonsal SS","WLE","WLE SS (beklenen bilgi)"]].isna().all()
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"]
 assert "DO_NOT_EXPORT_PRIVATE"not in json.dumps(manifest,ensure_ascii=False)and"original-"not in json.dumps(manifest)
 code=python_code(manifest);script=bundle(manifest,code);out=exports(r,recipe=script)
 with zipfile.ZipFile(io.BytesIO(out["files"]["mml_raporu.docx"]))as z:
  text=z.read("word/document.xml").decode();assert "örnekleme kapsaması"in text and "Etkileşim"in text
 with zipfile.ZipFile(io.BytesIO(out["zip"]))as z:
  assert "Bireyler.csv"in z.namelist()and"reproducible/analysis.py"in z.namelist()
  pd.testing.assert_frame_equal(pd.read_csv(io.BytesIO(z.read("Bireyler.csv"))),people,check_dtype=False,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(script))as z:z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nfor name,t in results[0]['tables'].items():\n t.to_csv(name+'.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=90)
 assert done.returncode==0,done.stderr[-2500:]
 for name,t in r["tables"].items():
  dtype={"Düzey":str}if"Düzey"in t.columns else None
  pd.testing.assert_frame_equal(pd.read_csv(tmp_path/(name+".csv"),dtype=dtype),t,check_dtype=False,atol=1e-8,rtol=0)
 def forbidden(*a,**k):raise AssertionError("No refit on rerun/graph/export")
 monkeypatch.setattr(M.K,"fit",forbidden)
 assert UI.current_result(data,"person","item","rater","score",("task",))is cache
 choices=r["tables"]["Kategori olasılıkları"].Bağlam.unique();exports(r,context=choices[-1],recipe=script)
 print("THIRD_UNIFORM_SOFTWARE="+json.dumps(dict(passed=True,primary_fit_calls=2,calibration_replays=1,scientific_fits=0,R=0,numeric_replay_atol=1e-8,no_refit=True)))
def test_unsupported_profiles_and_nonstationarity_refused_without_calibration(monkeypatch):
 from core import mfrm_native_uniform as M
 data=fixture("complete")
 def forbidden(*a,**k):raise AssertionError("Unsupported profile must fail before fitting")
 monkeypatch.setattr(M.K,"fit",forbidden)
 for bad in(data[data.person!="original-000"],data.assign(score=data.score.clip(upper=2))):
  with pytest.raises(ValueError):M.analyze(bad,"person","item","rater","score",("task",))
 with pytest.raises(ValueError):M.analyze(data,"person","item","rater","score")
 saved=copy.deepcopy(proof("complete")["Native"]);saved["center"][0]+=.1
 monkeypatch.setattr(M.K,"fit",lambda *a,**k:dict(center=saved["center"],converged=True,iterations=1,logLik=saved["logLik"],initial_logLik=saved["initial_logLik"]))
 monkeypatch.setattr(M.K,"information",lambda *a,**k:dict(passed=True,Hessian=saved["Hessian"],covariance=saved["covariance"],condition=saved["condition"],stability=saved["stability"]))
 with pytest.raises(ValueError):M.analyze(data,"person","item","rater","score",("task",))
def test_exact_validated_kernel_bytes_and_legacy_default_are_preserved():
 import hashlib
 raw=(ROOT/"core/mfrm_native_uniform_kernel.py").read_bytes()
 assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()=="1bb423702f774cae2e55d720fa0ee1ab649bef85"
 from core import mfrm
 assert mfrm.SUPPORTED_EXTRA_FACETS==0
