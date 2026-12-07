"""Explicitly weighted mathematical response patterns, existing item point, no item fit or R."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def weights():return np.array([np.roll([0,1,3,4],j%4)for j in range(8)])
@pytest.mark.parametrize("partial",[False,True])
def test_actual_first_score_exports_and_genuine_replay_no_refit(partial,tmp_path,monkeypatch):
 import mirt
 from core import reproducible as cap
 import core.irt_nominal_total as N
 from ui import irt_python_library_view as UI
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 from core.irt_python_mirt_report import build_report
 from reports.irt_masked_report import exports
 def forbidden(*a,**k):raise AssertionError("No new item fit")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 monkeypatch.setattr(UI,"st",SimpleNamespace(session_state={}))
 masks=[3,15,85,127,170,255]if partial else[255]*6
 x=np.array([[(n+j)%4 if mask&(1<<j)else np.nan for j in range(8)]for n,mask in enumerate(masks)],float)
 x=np.vstack([x,np.full(8,np.nan)]);ids=["mathematical-"+str(i)for i in range(len(x))]
 rec=cap.Recorder("MTK NRM");token=cap._ACTIVE.set(rec)
 try:
  raw=json.loads((ROOT/N.ASSETS[1]).read_text())["fit"]["parameters"]
  point=cap.public_call("core.irt_nominal_total","archived_point",item_parameters={k:np.asarray(v)for k,v in raw.items()})
  saved=dict(key=("completed-NRM-item-point",),outcome=point)
  result=UI._person_table(saved,x,"NRM",ids,"EAPsum",score_weights=weights())
  assert UI._person_table(saved,x,"NRM",ids,"EAPsum",score_weights=weights())is result
 finally:cap._ACTIVE.reset(token)
 assert len(rec.calls)==2 and not rec.errors,rec.errors
 assert result.Birey.tolist()==ids and result.iloc[-1][["Yetenek (θ)","SH (θ)"]].isna().all()
 assert np.isfinite(result.iloc[:-1][["Yetenek (θ)","SH (θ)"]].to_numpy(float)).all()
 proof=json.loads((ROOT/N.ASSETS[0]).read_text())
 for n,mask in enumerate(masks):
  ref=proof["samples"][str(mask)];total=int(result["Ağırlıklı toplam"].iloc[n]);i=ref["totals"].index(total)
  np.testing.assert_allclose(result.loc[n,["Yetenek (θ)","SH (θ)"]].to_numpy(float),[ref["theta"][i],ref["SD"][i]],rtol=0,atol=1e-6)
 report=build_report(point,model="NRM",items=["Item_"+str(i+1)for i in range(8)],labels=("A","B","C","D"))
 files=exports(report,dict(metadata={"Puanlama":N.WARNING},tables={}),pd.DataFrame(x),result,ids)
 exported=pd.read_excel(io.BytesIO(files["xlsx"]),sheet_name="Kisi_Yetenekleri")
 np.testing.assert_allclose(exported[["Yetenek (θ)","SH (θ)"]],result[["Yetenek (θ)","SH (θ)"]],rtol=0,atol=1e-12,equal_nan=True)
 with zipfile.ZipFile(io.BytesIO(files["zip"]))as z:
  csv=pd.read_csv(z.open("Kisi_Yetenekleri.csv"));assert "Kategori puanları"in csv
  np.testing.assert_allclose(csv[["Yetenek (θ)","SH (θ)"]],result[["Yetenek (θ)","SH (θ)"]],rtol=0,atol=1e-12,equal_nan=True)
 with zipfile.ZipFile(io.BytesIO(files["docx"]))as z:assert "örüntü EAP"in z.read("word/document.xml").decode()
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"];code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/"+N.ASSETS[0]in z.namelist();z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text("import mirt\ndef forbidden(*a,**k):raise RuntimeError('No item refit')\nmirt.fit_mirt=forbidden\n"+code+"\nresults[1].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-2000:]
 pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"actual.csv"),result,check_dtype=False,atol=1e-8,rtol=0)
 changed=UI._person_table(saved,x,"NRM",ids,"EAPsum",score_weights=weights()[:,[1,0,2,3]])
 assert changed is not result and not changed["Kategori puanları"].equals(result["Kategori puanları"])
 assert saved["outcome"]is point
 print("SECOND_NRM_TOTAL_SOFTWARE="+json.dumps(dict(partial=partial,new_itemfits=0,R=0,replay=True,changed_weights_no_refit=True)))
def test_no_implicit_ordinal_weights_invalid_profile_or_blank_score():
 from core.irt_nominal_total import archived_point,person_scores
 from core.irt_polytomous_methods import person_scores as old
 p=archived_point();x=np.zeros((2,8));w=weights()
 for bad in(np.tile(np.arange(4),(8,1)),np.full((8,4),np.nan),np.ones((8,4))):
  with pytest.raises(ValueError):person_scores(p,x,score_weights=bad)
 with pytest.raises(ValueError):old(p,x,method="EAPsum")
 p.estimation="MAP"
 with pytest.raises(ValueError):person_scores(p,x,score_weights=w)
 p.estimation="ML";blank=person_scores(p,np.full((1,8),np.nan),score_weights=w)
 assert blank[["Yetenek (θ)","SH (θ)"]].isna().all().all()
