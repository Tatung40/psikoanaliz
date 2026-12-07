"""New conditional residual path: reuse saved calibration, real exporters and no-fit replay."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def inputs(case):
 from core import mfrm as M
 base=ROOT/"validation/mfrm/tam_output"/case
 data=pd.read_csv(ROOT/"examples/mfrm"/(case+".csv"));data["private_note"]="NEVER_INCLUDE_THIS_FIELD"
 raw=dict(xsi=pd.read_csv(base/"parameters.csv"),persons=pd.read_csv(base/"persons.csv",dtype={"person":str}),
  summary=pd.read_csv(base/"summary.csv").set_index("key").value.to_dict(),versions=(base/"versions.txt").read_text().splitlines())
 return data,raw
def test_existing_R_group_values_and_label_order_no_calibration():
 from core import mfrm as M
 from core import mfrm_zstd as Z
 reference=json.loads((ROOT/"validation-output/master/third_zstd/R_RAW.json").read_text())["groups"]
 for case in("balanced_3facet","interaction_bias"):
  data,raw=inputs(case);d,_=M.prepare(data,"person_id","item_id","rater_id","score")
  params=M.unpack(raw["xsi"],["rater"]);theta=raw["persons"].set_index("person").eap
  table=Z.conditional_table(d,params,theta)
  for row in table.to_dict("records"):
   field="item"if row["Yüzey"]=="Madde"else"rater";r=reference[case+"|"+field+"|"+row["Düzey"]]
   assert row["N"]==r["n"]
   for name,ref in(("Infit ZSTD","infit_ZSTD"),("Outfit ZSTD","outfit_ZSTD")):assert abs(row[name]-r[ref])<=1e-8
  changed=d.iloc[::-1].reset_index(drop=True)
  pd.testing.assert_frame_equal(Z.conditional_table(changed,params,theta),table,atol=1e-10,rtol=0)
def test_real_cached_TAM_result_first_postprocess_exports_replay_and_no_refit(tmp_path,monkeypatch):
 from core import mfrm as M,reproducible as cap
 from core import mfrm_zstd as Z
 from ui import mfrm_view as UI
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 data,raw=inputs("balanced_3facet");loads=[]
 def cached_calibration(*args,**kwargs):loads.append(1);return raw
 result=M.analyze(data,"person_id","item_id","rater_id","score",engine=cached_calibration)
 assert len(loads)==1
 monkeypatch.setattr(UI,"st",SimpleNamespace(session_state={}))
 rec=cap.Recorder("Koşullu MFRM artık uyumu");token=cap._ACTIVE.set(rec)
 try:
  view=UI._conditional_residual_view(result,data,"person_id","item_id","rater_id","score",M.present(result))
  again=UI._conditional_residual_view(result,data,"person_id","item_id","rater_id","score",M.present(result))
 finally:cap._ACTIVE.reset(token)
 assert not rec.errors and len(rec.calls)==1
 assert rec.calls[0]["module"]=="core.mfrm_zstd"and rec.calls[0]["function"]=="conditional_table"
 table=view["tables"][Z.TABLE];pd.testing.assert_frame_equal(table,again["tables"][Z.TABLE])
 assert Z.NOTE in view["notes"]and len(loads)==1
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"]
 serialized=json.dumps(manifest,ensure_ascii=False);assert "NEVER_INCLUDE_THIS_FIELD"not in serialized and "S0000"not in serialized
 code=python_code(manifest);recipe=bundle(manifest,code);files=UI._exports(result,view,{},recipe)
 book=pd.read_excel(io.BytesIO(files["mfrm_sonuclari.xlsx"]),sheet_name=Z.TABLE[:31])
 pd.testing.assert_frame_equal(book,table,check_dtype=False,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(files["mfrm_raporu.docx"]))as z:
  document=z.read("word/document.xml").decode();assert Z.TABLE in document and "standart normal"in document
 with zipfile.ZipFile(io.BytesIO(files["mfrm.zip"]))as z:
  assert Z.TABLE+".csv"in z.namelist()and"reproducible/analysis.py"in z.namelist()
  exported=pd.read_csv(io.BytesIO(z.read(Z.TABLE+".csv")))
  pd.testing.assert_frame_equal(exported,table,check_dtype=False,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(recipe))as z:z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nresults[-1].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=45)
 assert done.returncode==0,done.stderr[-3000:]
 pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"actual.csv"),table,check_dtype=False,atol=1e-8,rtol=0)
 def forbidden(*args,**kwargs):raise AssertionError("No calibration on cached postprocess or export")
 monkeypatch.setattr(M,"analyze",forbidden);monkeypatch.setattr(M,"run_tam",forbidden)
 assert Z.TABLE in UI._conditional_residual_view(result,data,"person_id","item_id","rater_id","score",M.present(result))["tables"]
 UI._exports(result,view,{},recipe)
 print("THIRD_ZSTD_PRODUCTION="+json.dumps(dict(cached_actual_calibration_loads=1,new_item_calibrations=0,new_person_scores_in_reference=0,new_software_fit_calls=0,genuine_postprocess_replay=True)))
def test_original_gates_and_bad_inputs_fail_closed(monkeypatch):
 from core import mfrm as M
 from core import mfrm_zstd as Z
 data,raw=inputs("balanced_3facet");d,_=M.prepare(data,"person_id","item_id","rater_id","score");p=M.unpack(raw["xsi"],["rater"]);t=raw["persons"].set_index("person").eap
 bad=t.copy();bad.iloc[0]=np.nan
 with pytest.raises(ValueError):Z.conditional_table(d,p,bad)
 with pytest.raises(ValueError):Z.conditional_table(d,p,t,facets=("rater","facet1"))
 monkeypatch.setattr(Z,"_blob",lambda *a:"WRONG")
 with pytest.raises(ValueError):Z.conditional_table(d,p,t)
 assert M.evidence()["fit_zstd"]["status"]=="NOT CERTIFIED"
