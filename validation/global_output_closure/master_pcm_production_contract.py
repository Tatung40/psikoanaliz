"""Use actual completed independent PCM item fits; no repeated calibration or R."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
def test_actual_PCM_fullcov_link_exports_and_replay_no_refit(tmp_path,monkeypatch):
 import mirt
 from core import reproducible as cap
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 from ui import equating_view as V
 from core.equating_link_uncertainty import archived_pcm_form,sampling_packet,link
 def forbidden(*a,**k):raise AssertionError("Saved form presentation/linking must not calibrate")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 rec=cap.Recorder("Test Eşitleme: MTK Bağlantılama (ML belirsizliği)");token=cap._ACTIVE.set(rec);packets=[];original=[]
 try:
  for form in("X","Y"):
   point=json.loads((ROOT/"validation/global_output_closure"/("MASTER_PCM_"+form+"_ITEM_POINT.json")).read_text())["fit"]
   outcome=cap.public_call("core.equating_link_uncertainty","archived_pcm_form",form,item_parameters={k:np.asarray(v)for k,v in point["parameters"].items()})
   x=pd.read_csv(ROOT/"validation-output/master/pcm_link"/form/"data.csv")
   original.append((outcome,{k:np.asarray(v).copy()for k,v in outcome.fit.model.parameters.items()}))
   packet=cap.public_call("core.equating_link_uncertainty","sampling_packet",outcome,x.to_numpy(),list(x))
   assert packet["model"]=="PCM"and np.shape(packet["covariance"])==(24,24)
   A=np.asarray(packet["covariance"]);assert np.max(abs(A-np.diag(np.diag(A))))>1e-6 # genuine cross-item covariance retained
   packets.append(packet)
  result=cap.public_call("core.equating_link_uncertainty","link",*packets,"mean (A=1)",independent_forms_declared=True)
 finally:cap._ACTIVE.reset(token)
 assert not rec.errors and len(rec.calls)==5,rec.errors
 proof=json.loads((ROOT/"validation/global_output_closure/MASTER_PCM_LINK_EVIDENCE.json").read_text());reference=proof["R_mean_reference"]
 table=result["tables"]["Bağlantılama belirsizliği"];assert table.A[0]==1 and table.SE_A[0]==0 and table.Cov_AB[0]==0
 assert abs(table.B[0]-reference["B"])<=1e-5
 assert abs(table.SE_B[0]-reference["SE_B"])<=1e-5+.001*reference["SE_B"]
 entry=dict(key="actual-completed-PCM-pair",result=result,bundle=None)
 V._exports("actualPCM","PCM bağlantılama",entry,"tcc");b=entry["bundle"];V._exports("actualPCM","PCM bağlantılama",entry,"tcc");assert entry["bundle"]is b
 q=pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Bağlantılama belirsizliği")
 np.testing.assert_allclose(q[["A","B","SE_A","SE_B","Cov_AB"]],table[["A","B","SE_A","SE_B","Cov_AB"]],rtol=0,atol=1e-12)
 with zipfile.ZipFile(io.BytesIO(b["docx"]))as z:assert "SE_B"in z.read("word/document.xml").decode()
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:assert {"sonuclar.csv","sonuclar.xlsx","akademik_rapor.docx","grafik.png","manifest.json"}<=set(z.namelist())
 assert b"SE_B"in b["csv"]
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"];code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/validation/global_output_closure/MASTER_PCM_LINK_EVIDENCE.json"in z.namelist();z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text("import mirt\ndef nofit(*a,**k):raise RuntimeError('No refit')\nmirt.fit_mirt=nofit\n"+code+"\nresults[4]['tables']['Bağlantılama belirsizliği'].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=90)
 assert done.returncode==0,done.stderr[-2000:]
 np.testing.assert_allclose(pd.read_csv(tmp_path/"actual.csv")[["A","B","SE_A","SE_B","Cov_AB"]],table[["A","B","SE_A","SE_B","Cov_AB"]],rtol=0,atol=1e-8)
 for outcome,old in original:
  for k,v in old.items():np.testing.assert_array_equal(outcome.fit.model.parameters[k],v)
 print("MASTER_PCM_SOFTWARE_FITS=0; packet information4 (original+freshprocess); R0")
def test_PCM_invalid_profiles_dependence_and_no_MAP_substitute():
 from core.equating_link_uncertainty import archived_pcm_form,sampling_packet,link
 outcome=archived_pcm_form("X");x=pd.read_csv(ROOT/"validation-output/master/pcm_link/X/data.csv")
 for bad in (x.iloc[:-1].to_numpy(),x.to_numpy().astype(float)):
  if bad.shape==x.shape:bad[0,0]=np.nan
  with pytest.raises(ValueError):sampling_packet(outcome,bad,list(x))
 outcome.estimation="MAP"
 with pytest.raises(ValueError):sampling_packet(outcome,x.to_numpy(),list(x))
 with pytest.raises(ValueError):link({"model":"PCM"},{"model":"PCM"},"mean (A=1)")
 with pytest.raises(ValueError):link({"model":"PCM"},{"model":"PCM"},"haebara",independent_forms_declared=True)
