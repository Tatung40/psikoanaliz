"""Genuine retained-point postprocessing, exports and fresh-process replay; zero new REML fits."""
import io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.parametrize("case",(4,9))
def test_actual_boundary_point_exports_and_replay(case,tmp_path,monkeypatch):
 from core import reproducible as cap
 from core import generalizability_advanced as ga
 from ui.generalizability_view import exports
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 e=json.loads((ROOT/"validation/gtheory_advanced/evidence.json").read_text());prefix="test_independent_r_reml_mappin"+str(case)+"/"
 files={v["path"][len(prefix):]:v["content"]for v in e["files"]if v["path"].startswith(prefix)}
 df=pd.read_csv(io.StringIO(files["normalized.csv"]));settings=json.loads(files["settings.json"])
 df.score=df.score*settings["score_scale"]+settings["score_center"]
 var=pd.read_csv(io.StringIO(files["python_variance.csv"])).set_index("source")
 settings.update(design="p x (i:r)",columns={f:f for f in ("p","r","i")},score="score")
 transport=subprocess.run
 def nofit(*a,**k):
  if a and isinstance(a[0],(list,tuple))and Path(str(a[0][0])).name in ("R","Rscript"):raise AssertionError("Unexpected R fit")
  return transport(*a,**k)
 monkeypatch.setattr(ga.subprocess,"run",nofit)
 rec=cap.Recorder("G ve D");token=cap._ACTIVE.set(rec)
 try:result=cap.public_call("core.generalizability_boundary","retained_point",df,var,settings,{"p":[8],"r":[3,6],"i":[4,8]})
 finally:cap._ACTIVE.reset(token)
 tables,assets,report=exports(result,.8)
 assert len(assets["G_D.xlsx"])>1000 and b"LIMITED"in assets["RAPOR.txt"]
 assert set(("variance.csv","g.csv","errors.csv","d.csv"))<=set(assets)
 assert result["profile_ci"].empty and result["settings"]["convergence"]["singular"]
 assert not result["settings"]["convergence"]["converged"]
 for name in ("g","errors","d"):
  got=pd.read_csv(io.BytesIO(assets[name+".csv"]),index_col=0)
  np.testing.assert_allclose(got.select_dtypes("number"),tables[name].select_dtypes("number"),atol=1e-12,rtol=0)
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"]
 assert len(manifest["calls"])==1 and manifest["calls"][0]["function"]=="retained_point"
 code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/validation/global_output_closure/MASTER_GT_BOUNDARY_EVIDENCE.json"in z.namelist()
  z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text("import subprocess\n_transport=subprocess.run\ndef _no_R(*a,**k):\n if a and isinstance(a[0],(list,tuple)) and str(a[0][0]).split('/')[-1] in ('R','Rscript'): raise AssertionError('R/fit forbidden')\n return _transport(*a,**k)\nsubprocess.run=_no_R\n"+code+"\nresults[0]['d'].to_csv('actual.csv',index=False)\n")
 # Restore only subprocess transport for the fresh process; its internal R call remains forbidden.
 monkeypatch.undo()
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-2000:]
 np.testing.assert_allclose(pd.read_csv(tmp_path/"actual.csv"),result["d"],atol=1e-8,rtol=0)
