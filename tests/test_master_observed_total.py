"""Actual observed-total postprocessing, exports and fresh-process replay; zero item fits."""
import copy,io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
from tests.test_global_output_batch2 import fixed
ROOT=Path(__file__).resolve().parents[1]
def test_partial_RSM_first_call_exports_replay_cache_and_blank(tmp_path,monkeypatch):
 import mirt
 from core import reproducible as capture
 from ui.irt_rsm_view import _selected_persons,_safe
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 from core.academic_result_schema import build_result
 from reports.academic_docx import build_academic_docx
 def nofit(*a,**k):raise AssertionError("Scoring/export must not fit items")
 monkeypatch.setattr(mirt,"fit_mirt",nofit)
 f,x=fixed();ids=["synthetic-"+str(i)for i in range(len(x))];original=copy.deepcopy(f)
 rec=capture.Recorder("MTK: RSM");token=capture._ACTIVE.set(rec)
 try:
  req={"result":{"fit":f}}
  got=_selected_persons(req,"EAPsum",ids)
  assert len(rec.calls)==1 and not rec.errors
  assert _selected_persons(req,"EAPsum",ids)is got and len(rec.calls)==1
 finally:capture._ACTIVE.reset(token)
 assert got.Birey.tolist()==ids and got.iloc[-1][["Yetenek (θ)","SH (θ)"]].isna().all()
 assert np.isfinite(got.iloc[34:38][["Yetenek (θ)","SH (θ)"]].to_numpy(float)).all()
 # Same fixed R observations, not a new calibration or numerical R experiment.
 path=ROOT/"validation-output/master/rsm/R_FINE.csv"
 if path.is_file():reference=pd.read_csv(path)
 else:reference=pd.DataFrame(json.loads((ROOT/"validation/global_output_closure/MASTER_RSM_EXAMPLES.json").read_text()))
 for i in range(34,38):
  mask=int(np.sum(np.isfinite(x[i]).astype(int)*(1<<np.arange(8))));total=int(np.nansum(x[i]))
  rr=reference[(reference["mask"]==mask)&(reference["score"]==total)].iloc[0]
  assert abs(got.loc[i,"Yetenek (θ)"]-rr.theta)<=.001
  assert abs(got.loc[i,"SH (θ)"]-rr.SD)<=1e-5+.001*abs(rr.SD)
 b=io.BytesIO()
 with pd.ExcelWriter(b,engine="openpyxl")as w:_safe(got).to_excel(w,sheet_name="Kişiler",index=False)
 pd.testing.assert_frame_equal(pd.read_excel(io.BytesIO(b.getvalue())),got,check_dtype=False,check_flags=False,rtol=1e-12,atol=1e-12)
 pd.testing.assert_frame_equal(pd.read_csv(io.StringIO(_safe(got).to_csv(index=False))),got,check_dtype=False,check_flags=False,rtol=1e-12,atol=1e-12)
 tab=got.astype(object).where(pd.notna(got),None)
 doc=build_academic_docx(build_result(family="IRT",model="RSM",n=len(x),k=8,tables={"Kişiler":tab.to_dict("records")},warnings=["Gözlenen form toplamına ve sabit madde katsayılarına koşullu; güven aralığı sertifikası değildir."]),standardize=False)
 with zipfile.ZipFile(io.BytesIO(doc))as z:assert "EAPsum"in z.read("word/document.xml").decode()
 manifest=replay_manifest(rec);assert not manifest["unsupported"]
 code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/core/irt_observed_total.py"in z.namelist()
  assert "runtime/validation/global_output_closure/MASTER_RSM_EVIDENCE.json"in z.namelist()
  z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nresults[0].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-4000:]
 pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"actual.csv"),got,check_dtype=False,check_flags=False,atol=1e-8,rtol=0)
 for k,v in f.items():
  if isinstance(v,np.ndarray):np.testing.assert_equal(v,original[k])
  else:assert v==original[k]
def test_unregistered_partial_profile_still_refused():
 from core.irt_rsm_person_methods import person_scores
 f,x=fixed();f["sd"]+=.01
 with pytest.raises(ValueError,match="EAPsum"):person_scores(f,method="EAPsum")
