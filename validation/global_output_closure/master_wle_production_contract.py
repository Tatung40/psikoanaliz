"""Actual fixed-point WLE exports/replay, no new item calibration or R."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def data():
 return np.array([[(n*(i+1)+i*i+n//5)%5 for i in range(10)]for n in range(32)],float)
def test_WLE_actual_reference_export_replay_cache_no_fit(tmp_path,monkeypatch):
 import mirt
 from core import reproducible as capture
 import core.irt_mirt_weighted as w
 from ui.irt_multidim_view import _selected_weighted
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 from reports.irt_multidim_report import downloads
 from core.academic_result_schema import build_result
 from reports.academic_docx import build_academic_docx
 def nofit(*a,**k):raise AssertionError("Conditional WLE must not fit items")
 monkeypatch.setattr(mirt,"fit_mirt",nofit)
 rec=capture.Recorder("Çok Boyutlu MTK (MIRT)");token=capture._ACTIVE.set(rec)
 x=data();ids=["synthetic-"+str(i)for i in range(32)]
 try:
  point=json.loads((ROOT/"validation/global_output_closure/MASTER_M255_ITEM_POINT.json").read_text())["fit"]["parameters"]
  fit=capture.public_call("core.irt_mirt_weighted","archived_point",item_parameters={k:np.asarray(v)for k,v in point.items()})
  original={k:np.asarray(v).copy()for k,v in fit.model.parameters.items()}
  saved={"outcome":{"fit":fit,"coded":pd.DataFrame(x)}}
  result=_selected_weighted(saved,ids)
  assert _selected_weighted(saved,ids)is result
  assert len(rec.calls)==2 and not rec.errors,rec.errors
 finally:capture._ACTIVE.reset(token)
 tab=result["tables"]["WLE"];cov=result["tables"]["WLEWeightedCovariance"]
 assert tab.ID.tolist()==ids and np.isfinite(tab[["F1","F2","Ağırlıklı eğrilik SS F1","Ağırlıklı eğrilik SS F2"]]).all().all()
 assert tab.KKT.max()<=1e-5 and result["metadata"]["WLE_item_fit_calls"]==0
 assert result["metadata"]["WLE_person_optimizer_calls"]==len(np.unique(x,axis=0)) # exact in-call deduplication
 rr=json.loads((ROOT/"validation-output/master/native_wle/M255_native_complete/R_ROOTS_RAW.json").read_text())
 for i,r in enumerate(rr):
  assert r["code"]==0
  V=np.linalg.inv(np.asarray(r["Hessian"]));S=np.sqrt(np.diag(V))
  assert np.max(abs(tab.loc[i,["F1","F2"]].to_numpy(float)-r["theta"]))<=.001
  C=cov.loc[i,["Cov11","Cov12","Cov21","Cov22"]].to_numpy(float).reshape(2,2)
  assert np.max(abs(C-V)/(S[:,None]*S[None,:]))<=.001
  assert np.all(abs(np.sqrt(np.diag(C))-S)<=1e-5+.001*S)
 report={"metadata":dict(result["metadata"],Model="GPCM",N=32,Dimensions=2,Converged=True,Inferential_status="WITHHELD",Limitations=result["metadata"]["WLE_uncertainty"]),"tables":result["tables"]}
 # Real MIRT page retains its actual item table when attaching WLE person tables.
 report["tables"]["Parameters"]=pd.DataFrame([dict(Item=i+1,F1=a[0],F2=a[1],**{"Step"+str(k+1):v for k,v in enumerate(b)})for i,(a,b)in enumerate(zip(fit.model.parameters["discrimination"],fit.model.parameters["steps"]))])
 out=downloads(report)
 book=pd.read_excel(io.BytesIO(out["xlsx"]),sheet_name="WLE")
 np.testing.assert_allclose(book[["F1","F2"]],tab[["F1","F2"]],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(out["zip"]))as z:
  q=pd.read_csv(z.open("WLEWeightedCovariance.csv"))
  np.testing.assert_allclose(q[["Cov11","Cov12","Cov21","Cov22"]],cov[["Cov11","Cov12","Cov21","Cov22"]],atol=1e-12,rtol=0)
 doc=build_academic_docx(build_result(family="IRT",model="GPCM fixed-point WLE",n=32,k=10,tables={"WLE":tab,"WLEWeightedCovariance":cov},warnings=[result["metadata"]["WLE_uncertainty"]]),standardize=False)
 with zipfile.ZipFile(io.BytesIO(doc))as z:assert "WLE"in z.read("word/document.xml").decode()
 manifest=replay_manifest(rec);assert not manifest["unsupported"]
 code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/validation/global_output_closure/MASTER_M255_ITEM_POINT.json"in z.namelist()
  assert "runtime/validation/global_output_batch2/mirt_wle_kernel.py"in z.namelist()
  z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nresults[1]['tables']['WLE'].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-2000:]
 pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"actual.csv"),tab,check_dtype=False,check_flags=False,atol=1e-8,rtol=0)
 for k,v in original.items():np.testing.assert_array_equal(fit.model.parameters[k],v)
def test_partial_blank_and_other_points_not_silently_scored():
 from core.irt_mirt_weighted import archived_point,person_scores
 fit=archived_point();x=data()[:3].copy();x[0,0]=np.nan;x[1,:]=np.nan
 r=person_scores(fit,x)["tables"]["WLE"]
 assert r.loc[:1,["F1","F2","Ağırlıklı eğrilik SS F1","Ağırlıklı eğrilik SS F2"]].isna().all().all()
 assert r.loc[0,"Gözlenen madde"]==9 and r.loc[1,"Gözlenen madde"]==0
 assert np.isfinite(r.loc[2,["F1","F2"]].to_numpy(float)).all()
 p=fit.model.parameters;p["steps"]=np.asarray(p["steps"])+.01;fit.model.set_parameters(**p)
 with pytest.raises(ValueError,match="katsayı"):person_scores(fit,data())
