import json
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1]
def test_all54_actual_psych_raw_endpoints_and_refusals():
 from core.reliability_intervals import feldt_interval
 raw=json.loads((ROOT/"validation-output/master/feldt/R_RAW.json").read_text())
 assert len(raw["rows"])==54 and raw["package"]=="2.6.9"
 for r in raw["rows"]:
  z=feldt_interval(r["alpha"],r["N"],r["k"],r["level"])
  np.testing.assert_allclose([z["lower"],z["upper"]],[r["lower"],r["upper"]],atol=1e-12,rtol=0)
 for a,n,k,c in ((0,30,3,.95),(-.1,30,3,.95),(.7,3,3,.95),(.7,30,1,.95),(.7,30,3,1.)):
  with pytest.raises(ValueError):feldt_interval(a,n,k,c)
def test_real_reliability_formula_and_freshprocess_replay(tmp_path):
 import io,os,subprocess,sys,zipfile
 from core import reproducible as cap
 from core.reliability_intervals import feldt_interval
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 n=np.arange(90.);d=pd.DataFrame({str(j):np.sin(n/8)+.2*np.cos(n*(j+1)/3)+.1*j for j in range(6)})
 rec=cap.Recorder("Güvenirlik");token=cap._ACTIVE.set(rec)
 try:r=cap.public_call("core.reliability","compute_reliability_indices",d,list(d),is_dichotomous=False)
 finally:cap._ACTIVE.reset(token)
 alpha=6/5*(1-d.var(ddof=1).sum()/d.sum(1).var(ddof=1));expected=feldt_interval(alpha,90,6)
 assert r["alpha_ci_lower"]==round(max(0.,expected["lower"]),4)
 assert r["alpha_ci_upper"]==round(min(1.,expected["upper"]),4)
 assert "genel veri"in r["alpha_ci_assumptions"] and "tek başına"in r["sem_margin_warning"]
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"]
 code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert "runtime/validation/global_output_closure/MASTER_FELDT_EVIDENCE.json"in z.namelist();z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text(code+"\nimport json\njson.dump({k:results[0][k]for k in ('alpha_ci_lower','alpha_ci_upper','cronbach_alpha','mcdonald_omega_raw')},open('actual.json','w'))\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-2000:]
 actual=json.loads((tmp_path/"actual.json").read_text())
 for k,v in actual.items():assert v==pytest.approx(r[k],abs=1e-8)
