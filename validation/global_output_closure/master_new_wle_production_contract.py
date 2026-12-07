"""Only newly recovered masks/point; cached R, genuine producer/replay, no item fits."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
@pytest.mark.parametrize("case",("M255_native_partial","EFA_native_complete","EFA_native_partial"))
def test_actual_new_WLE_registered_mask_exports_replay_no_fit(case,tmp_path,monkeypatch):
 import mirt
 from core import reproducible as cap
 from core.irt_mirt_weighted import archived_point
 from ui.irt_multidim_view import _selected_weighted
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 from reports.irt_multidim_report import downloads
 from core.academic_result_schema import build_result
 from reports.academic_docx import build_academic_docx
 def nofit(*a,**k):raise AssertionError("WLE selection must not fit items")
 monkeypatch.setattr(mirt,"fit_mirt",nofit)
 profile="M255"if case.startswith("M255")else"EFA";name="MASTER_M255_ITEM_POINT.json"if profile=="M255"else"MASTER_EFA_ITEM_POINT.json"
 point=json.loads((ROOT/"validation/global_output_closure"/name).read_text())["fit"];d=ROOT/"validation-output/master/canonical_root"/case
 x=pd.read_csv(d/"responses.csv");ref=json.loads((d/"R_EXACT_ROOTS_RAW.json").read_text());ids=["math-"+str(i)for i in range(32)]
 rec=cap.Recorder("Çok Boyutlu MTK (MIRT)");token=cap._ACTIVE.set(rec)
 try:
  fit=cap.public_call("core.irt_mirt_weighted","archived_point",item_parameters={k:np.asarray(v)for k,v in point["parameters"].items()},profile=profile)
  before={k:np.asarray(v).copy()for k,v in fit.model.parameters.items()};saved=dict(outcome=dict(fit=fit,coded=x))
  out=_selected_weighted(saved,ids);assert _selected_weighted(saved,ids)is out
 finally:cap._ACTIVE.reset(token)
 assert not rec.errors and len(rec.calls)==2,rec.errors
 table=out["tables"]["WLE"];cov=out["tables"]["WLEWeightedCovariance"];assert table.ID.tolist()==ids
 assert np.isfinite(table[["F1","F2","Ağırlıklı eğrilik SS F1","Ağırlıklı eğrilik SS F2"]]).all().all()
 for i,r in enumerate(ref):
  assert r["code"]in(1,2);R=np.linalg.inv(np.asarray(r["Hessian"]));s=np.sqrt(np.diag(R))
  assert np.max(abs(table.loc[i,["F1","F2"]].to_numpy(float)-r["theta"]))<=.001
  C=cov.loc[i,["Cov11","Cov12","Cov21","Cov22"]].to_numpy(float).reshape(2,2)
  assert np.max(abs(C-R)/np.outer(s,s))<=.001
  assert np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*s)
 assert table.KKT.max()<=1e-5 and out["metadata"]["WLE_item_fit_calls"]==0
 report=dict(metadata=dict(out["metadata"],Model="GPCM",N=32,Dimensions=2,Converged=True,Inferential_status="WITHHELD",Limitations=out["metadata"]["WLE_uncertainty"]),tables=dict(out["tables"]))
 report["tables"]["Parameters"]=pd.DataFrame([dict(Item=i+1,F1=a[0],F2=a[1],**{"Step"+str(k+1):v for k,v in enumerate(b)})for i,(a,b)in enumerate(zip(fit.model.parameters["discrimination"],fit.model.parameters["steps"]))])
 export=downloads(report);book=pd.read_excel(io.BytesIO(export["xlsx"]),sheet_name="WLE")
 np.testing.assert_allclose(book[["F1","F2"]],table[["F1","F2"]],rtol=0,atol=1e-12)
 with zipfile.ZipFile(io.BytesIO(export["zip"]))as z:
  q=pd.read_csv(z.open("WLEWeightedCovariance.csv"));np.testing.assert_allclose(q[["Cov11","Cov12","Cov21","Cov22"]],cov[["Cov11","Cov12","Cov21","Cov22"]],rtol=0,atol=1e-12)
 doc=build_academic_docx(build_result(family="IRT",model=profile+" fixed point WLE",n=32,k=x.shape[1],tables=out["tables"],warnings=[out["metadata"]["WLE_uncertainty"]]),standardize=False)
 with zipfile.ZipFile(io.BytesIO(doc))as z:assert "WLE"in z.read("word/document.xml").decode()
 manifest=replay_manifest(rec);assert not manifest["unsupported"];code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text("import mirt\ndef nofit(*a,**k):raise RuntimeError('No refit')\nmirt.fit_mirt=nofit\n"+code+"\nresults[1]['tables']['WLE'].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60);assert done.returncode==0,done.stderr[-2000:]
 pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"actual.csv"),table,check_dtype=False,check_flags=False,rtol=0,atol=1e-8)
 for k,v in before.items():np.testing.assert_array_equal(fit.model.parameters[k],v)
 print("MASTER_NEW_WLE_SOFTWARE",case,"itemfits0","person_optimizer_calls",out["metadata"]["WLE_person_optimizer_calls"]*2)
def test_new_EFA_unsupported_masks_blank_and_coordinates_still_refuse():
 from core.irt_mirt_weighted import archived_point,person_scores
 fit=archived_point(profile="EFA");x=np.array([[(n*(i+1)+i*i+n//5)%5 for i in range(15)]for n in range(3)],float)
 x[0,0]=np.nan;x[1,:]=np.nan;r=person_scores(fit,x)["tables"]["WLE"]
 assert r.loc[:1,["F1","F2"]].isna().all().all()
 p=fit.model.parameters;p["steps"]=np.asarray(p["steps"])+.01;fit.model.set_parameters(**p)
 with pytest.raises(ValueError,match="katsayı"):person_scores(fit,x)
