"""No R: two saved-point presentations plus one genuine altered-input calibration/replay."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def fixture(profile):
 from core.mfrm_native_gh import prepare_matrix
 raw=pd.read_csv(ROOT/"examples/mfrm/interaction_bias.csv");d,r,f,l,persons,c,X,x=prepare_matrix(raw,"person_id","item_id","rater_id","score")
 x=x[np.argsort(np.asarray(persons))].copy()
 if profile=="missing":x[(np.arange(300)[:,None]+2*np.arange(12)[None,:])%5==0]=np.nan
 rows=[dict(person="original-%03d"%n,item=str(j//3),rater=str(j%3),score=x[n,j])for n in range(300)for j in range(12)]
 data=pd.DataFrame(rows);data["private_note"]="DO_NOT_EXPORT_PRIVATE"
 blank=data.iloc[:12].copy();blank.person="original-blank";blank.score=np.nan
 return pd.concat([data,blank],ignore_index=True)
def proof(profile):return json.loads((ROOT/"validation/global_output_closure"/("MASTER_THIRD_INTERACTION_"+profile.upper()+"_PROOF.json")).read_text())
@pytest.mark.parametrize("profile",["complete","missing"])
def test_actual_saved_points_full_coupled_SE_LR_and_exports_without_refit(profile,monkeypatch):
 from core import mfrm_interaction_joint as M
 from reports.mfrm_native_gh_report import exports
 def forbidden(*a,**k):raise AssertionError("Completed reference calibration must be reused")
 monkeypatch.setattr(M.K,"fit",forbidden)
 p=proof(profile);r=M.analyze(fixture(profile),"person","item","rater","score")
 assert r["technical"]["fit_calls"]==0 and r["technical"]["archived_public_point_reused"]
 tab=r["tables"]["Etkileşim ölçüleri"];C=r["tables"]["Etkileşim ortak kovaryansı"].iloc[:,1:].to_numpy()
 np.testing.assert_allclose(tab["Etkileşim (logit)"],p["Native_interaction"]["gamma"],atol=1e-12,rtol=0)
 np.testing.assert_allclose(C,p["Native_interaction"]["covariance"],atol=1e-12,rtol=0)
 R=np.array(p["R_interaction"]["covariance"]);s=np.sqrt(np.diag(R));assert np.max(abs(C-R)/np.outer(s,s))<=.001
 assert abs(r["tables"]["LR istatistiği"].LR.iloc[0]-p["R_interaction"]["LR"])<=1e-5
 assert r["metadata"]["GA/p"]=="WITHHELD"and(r["tables"]["LR istatistiği"]["p-değeri"]=="WITHHELD").all()
 out=exports(r);book=pd.read_excel(io.BytesIO(out["files"]["mml_sonuclari.xlsx"]),sheet_name="Etkileşim ölçüleri",dtype={"Madde":str,"Puanlayıcı":str})
 pd.testing.assert_frame_equal(book,tab,check_dtype=False,atol=1e-12,rtol=0)
def test_genuine_cold_firstclick_all_tables_replay_and_no_refit(tmp_path,monkeypatch):
 from core import reproducible as cap
 from core import mfrm_interaction_joint as M
 from ui import mfrm_interaction_joint_view as UI
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 from reports.mfrm_native_gh_report import exports
 monkeypatch.setattr(UI,"st",SimpleNamespace(session_state={}))
 data=fixture("missing");i=data.score.first_valid_index();data.loc[i,"score"]=(data.loc[i,"score"]+1)%4
 data.index=["INDEX_NOT_FOR_EXPORT_%d"%i for i in range(len(data))]
 rec=cap.Recorder("Üç yüzeyli etkileşim");token=cap._ACTIVE.set(rec)
 try:
  cache=UI.current_result(data,"person","item","rater","score");r=cache["result"]
  assert UI.current_result(data,"person","item","rater","score")is cache
 finally:cap._ACTIVE.reset(token)
 assert not rec.errors,rec.errors
 assert [c["module"]for c in rec.calls]==["core.mfrm_interaction_joint"]and[c["function"]for c in rec.calls]==["analyze"]
 assert r["technical"]["fit_calls"]==2 and not r["technical"]["archived_public_point_reused"]
 assert r["technical"]["full_nuisance_included"]and r["technical"]["score_per_person"]<=1e-5
 assert r["technical"]["condition"]<=1e8 and r["technical"]["stability"]<=.001
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"]
 serialized=json.dumps(manifest,ensure_ascii=False)
 assert all(s not in serialized for s in("original-","DO_NOT_EXPORT_PRIVATE","INDEX_NOT_FOR_EXPORT"))
 code=python_code(manifest);script=bundle(manifest,code);out=exports(r,recipe=script)
 with zipfile.ZipFile(io.BytesIO(out["files"]["mml_raporu.docx"]))as z:assert "Ki-kare p-değeri"in z.read("word/document.xml").decode()
 with zipfile.ZipFile(io.BytesIO(out["zip"]))as z:
  assert "Etkileşim ölçüleri.csv"in z.namelist()and"reproducible/analysis.py"in z.namelist()
  tab=pd.read_csv(io.BytesIO(z.read("Etkileşim ölçüleri.csv")),dtype={"Madde":str,"Puanlayıcı":str})
  pd.testing.assert_frame_equal(tab,r["tables"]["Etkileşim ölçüleri"],check_dtype=False,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(script))as z:z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nfor name,t in results[0]['tables'].items():\n t.to_csv(name+'.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=90)
 assert done.returncode==0,done.stderr[-2500:]
 for name,t in r["tables"].items():
  dtype={"Madde":str,"Puanlayıcı":str}if"Madde"in t.columns else None
  pd.testing.assert_frame_equal(pd.read_csv(tmp_path/(name+".csv"),dtype=dtype),t,check_dtype=False,atol=1e-8,rtol=0)
 def forbidden(*a,**k):raise AssertionError("No refit on rerun/export/plot")
 monkeypatch.setattr(M.K,"fit",forbidden)
 assert UI.current_result(data,"person","item","rater","score")is cache
 exports(r,context=r["tables"]["Kategori olasılıkları"].Bağlam.iloc[-1],recipe=script)
 print("THIRD_INTERACTION_SOFTWARE="+json.dumps(dict(passed=True,primary_fit_calls=4,fresh_calibration_replays=2,numeric_replay_atol=1e-8,no_refit=True,R=0,scientific_fits=0)))
def test_unsupported_and_unverified_profiles_refused_without_fitting(monkeypatch):
 from core import mfrm_interaction_joint as M
 data=fixture("complete")
 def forbidden(*a,**k):raise AssertionError("No unsupported calibration")
 monkeypatch.setattr(M.K,"fit",forbidden)
 for bad in(data[data.person!="original-000"],data.assign(score=data.score.clip(upper=2))):
  with pytest.raises(ValueError):M.analyze(bad,"person","item","rater","score")
 with pytest.raises(ValueError):M.analyze(data,"person","item","rater","score",extra=("rater",))
def test_original_TAM_geometry_and_legacy_defaults_preserved():
 from core import mfrm,mfrm_interaction_joint as M
 assert mfrm.SUPPORTED_EXTRA_FACETS==0
 for profile in("complete","missing"):assert M._proof(profile)["comparison"]["passed"]
 geometry=json.loads((ROOT/M.ASSETS[3]).read_text())
 assert geometry["Native_TAM_map"]["max_absolute_gap"]==0
