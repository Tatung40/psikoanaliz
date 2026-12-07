"""Two representative genuine MML producer/export/replay checks. No new scientific references."""
import ast,copy,io,itertools,json,os,subprocess,sys,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def fixture(case):
 d=ROOT/"validation-output/master/mfrm_acceptance"/case;x=pd.read_csv(d/"data.csv",header=None).to_numpy(float);levels=[4,3]if case=="three_complete"else[4,3,2];contexts=list(itertools.product(*(range(n)for n in levels)));rows=[]
 for n in range(len(x)):
  for j,c in enumerate(contexts):rows.append(dict(person="original-%03d"%n,item=str(c[0]),rater=str(c[1]),**({"task":str(c[2])}if len(c)==3 else{}),score=x[n,j]))
 data=pd.DataFrame(rows);data["private_note"]="DO_NOT_EXPORT_PRIVATE"
 blank=data.iloc[:len(contexts)].copy();blank.person="original-blank";blank.score=np.nan
 return pd.concat([data,blank],ignore_index=True),d,levels
@pytest.mark.parametrize("case",["three_complete","four_missing"])
def test_genuine_first_click_fullcov_persons_exports_replay_and_cache(case,tmp_path,monkeypatch):
 from core import reproducible as cap
 from core import mfrm_native_gh as M
 from ui import mfrm_native_gh_view as UI
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 from reports.mfrm_native_gh_report import exports
 monkeypatch.setattr(UI,"st",SimpleNamespace(session_state={}))
 data,d,levels=fixture(case);extra=()if len(levels)==2 else("task",)
 rec=cap.Recorder("Çok yüzeyli MML");token=cap._ACTIVE.set(rec)
 try:
  cached=UI.current_result(data,"person","item","rater","score",extra);r=cached["result"]
  assert UI.current_result(data,"person","item","rater","score",extra)is cached
 finally:cap._ACTIVE.reset(token)
 assert not rec.errors,rec.errors
 expected_modules=["core.mfrm_native_gh","core.mfrm_zstd"]if not extra else["core.mfrm_native_gh"]
 assert [call["module"]for call in rec.calls]==expected_modules
 assert [call["function"]for call in rec.calls]==(["analyze","enrich_native"]if not extra else["analyze"])
 assert r["metadata"]["GA/p"]=="WITHHELD"and r["technical"]["fit_calls"]==1 and r["technical"]["Schur_gap"]<1e-8
 people=r["tables"]["Bireyler"];assert not people.Birey.str.contains("original-").any()
 if not extra:
  from core.mfrm_zstd import TABLE,NOTE
  assert TABLE in r["tables"]and NOTE in r["warnings"]
 assert people.iloc[-1][["EAP","Sonsal SS","WLE","WLE SS (beklenen bilgi)"]].isna().all()
 ref=json.loads((d/"R_ANALYTIC_RAW.json").read_text());C=np.array(ref["covariance"]);S=np.sqrt(np.diag(C));V=r["tables"]["Ortak serbest kovaryans"].iloc[:,1:].to_numpy()
 assert np.max(abs(V-C)/np.outer(S,S))<=.001
 assert np.all(abs(np.sqrt(np.diag(V))-S)<=1e-5+.001*S)
 masks=np.isfinite(pd.read_csv(d/"data.csv",header=None).to_numpy(float))@(2**np.arange(np.prod(levels)))
 R=json.loads((ROOT/"validation-output/master/mfrm_scores"/case/"R_SCORING_RAW.json").read_text())["records"]
 for i in range(len(people)-1):
  q=R[str(int(masks[i]))];total=int(people["Ham toplam"].iloc[i])
  for col,field,tol in(("EAP","EAP",1e-6),("Sonsal SS","SD",1e-6),("WLE","WLE",1e-4),("WLE SS (beklenen bilgi)","SE",1e-4)):
   assert abs(people[col].iloc[i]-q[field][total])<=tol
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"];serialized=json.dumps(manifest,ensure_ascii=False)
 assert "DO_NOT_EXPORT_PRIVATE"not in serialized and "original-"not in serialized
 code=python_code(manifest);script=bundle(manifest,code);out=exports(r,recipe=script)
 book=pd.read_excel(io.BytesIO(out["files"]["mml_sonuclari.xlsx"]),sheet_name="Bireyler")
 np.testing.assert_allclose(book[["EAP","Sonsal SS","WLE"]],people[["EAP","Sonsal SS","WLE"]],atol=1e-12,rtol=0,equal_nan=True)
 if not extra:
  zbook=pd.read_excel(io.BytesIO(out["files"]["mml_sonuclari.xlsx"]),sheet_name=TABLE[:31],dtype={"Düzey":str})
  pd.testing.assert_frame_equal(zbook,r["tables"][TABLE],check_dtype=False,atol=1e-12,rtol=0)
  import openpyxl
  ws=openpyxl.load_workbook(io.BytesIO(out["files"]["mml_sonuclari.xlsx"]))[TABLE[:31]]
  assert ws.cell(2,2).data_type=="s"  # The workbook preserves identifier strings; reader inference must not recode them.
  with zipfile.ZipFile(io.BytesIO(out["zip"]))as z:
   zcsv=pd.read_csv(io.BytesIO(z.read(TABLE+".csv")),dtype={"Düzey":str})
   pd.testing.assert_frame_equal(zcsv,r["tables"][TABLE],check_dtype=False,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(out["files"]["mml_raporu.docx"]))as z:assert "örnekleme kapsaması"in z.read("word/document.xml").decode()
 with zipfile.ZipFile(io.BytesIO(out["zip"]))as z:
  assert "Bireyler.csv"in z.namelist()and"reproducible/analysis.py"in z.namelist()
 with zipfile.ZipFile(io.BytesIO(script))as z:z.extractall(tmp_path)
 extra_code=""if extra else"\nresults[-1]['tables']["+repr(TABLE)+"].to_csv('actual_zstd.csv',index=False)\n"
 (tmp_path/"analysis.py").write_text(code+"\nresults[0]['tables']['Bireyler'].to_csv('actual.csv',index=False)\n"+extra_code)
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=90)
 assert done.returncode==0,done.stderr[-2000:]
 pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"actual.csv"),people,check_dtype=False,atol=1e-8,rtol=0)
 if not extra:pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"actual_zstd.csv",dtype={"Düzey":str}),r["tables"][TABLE],check_dtype=False,atol=1e-8,rtol=0)
 def forbidden(*a,**k):raise AssertionError("No refit on rerun, graph or export")
 monkeypatch.setattr(M.K,"fit",forbidden)
 assert UI.current_result(data,"person","item","rater","score",extra)is cached
 choices=r["tables"]["Kategori olasılıkları"].Bağlam.unique();exports(r,context=choices[-1],recipe=script)
 print("SECOND_MFRM_PRODUCTION="+json.dumps(dict(case=case,primary_fit_calls=2,science_fits=0,R=0,replay=True,cache_no_refit=True)))
def test_exact_computational_AST_preserved_only_archive_IO_removed():
 old=ast.parse((ROOT/"validation/global_output_closure/second_mfrm_kernel.py").read_text());new=ast.parse((ROOT/"core/mfrm_native_gh_kernel.py").read_text())
 old={n.name:n for n in old.body if isinstance(n,ast.FunctionDef)};new={n.name:n for n in new.body if isinstance(n,ast.FunctionDef)}
 dropped=[n for n in old["fit"].body if isinstance(n,ast.Expr)and any(isinstance(q,ast.Constant)and q.value=="validation-output/master/second_mfrm_pilot/NATIVE_CALIBRATION_RAW.json"for q in ast.walk(n))]
 assert len(dropped)==1;old["fit"].body=[n for n in old["fit"].body if n not in dropped]
 for name in("contrast","objective","information","fit"):assert ast.dump(old[name])==ast.dump(new[name])
def test_unsupported_and_raw_gradient_guard_without_fitting(monkeypatch):
 from core import mfrm_native_gh as M
 data,d,_=fixture("three_complete")
 bad=data.copy();bad.score=np.nan
 with pytest.raises(ValueError):M.analyze(bad,"person","item","rater","score")
 bad=data.copy();bad.score=bad.score.clip(upper=2)
 with pytest.raises(ValueError):M.analyze(bad,"person","item","rater","score")
 ref=copy.deepcopy(json.loads((ROOT/M.ASSETS[0]).read_text())["records"]["three_complete"]["Native"])
 ref["center"][0]+=.1;ref["passed"]=True
 monkeypatch.setattr(M.K,"fit",lambda *a,**k:ref)
 with pytest.raises(ValueError):M.analyze(data,"person","item","rater","score")
