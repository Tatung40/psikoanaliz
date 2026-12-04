"""ONE deterministic independent R equate SEE batch; no calibration/bootstrap."""
import hashlib,json,subprocess,tempfile,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from core.equating_ctt import equate_groups,freq
from validation.global_output_batch3.see_candidate import eg_linear_see
ROOT=Path(__file__).resolve().parents[2]
def run():
 start=time.perf_counter()
 with tempfile.TemporaryDirectory()as tmp:
  output=Path(tmp)/"reference.json"
  p=subprocess.run(["Rscript",str(Path(__file__).with_name("see_reference.R")),str(output)],capture_output=True,text=True,timeout=60)
  if p.returncode:return dict(passed=False,diagnostic=p.stderr[-1800:],item_calibrations=0,Monte_Carlo=0)
  r=json.loads(output.read_text());report=dict(protocol_commit="c2ec023fb142d6a26e3e47b99f90d507e6a9ef3e",reference=r,fixtures={},item_calibrations=0,Monte_Carlo=0)
  for name,ref in r["fixtures"].items():
   source=ROOT/"validation/equating/fixtures"/(name+".csv");d=pd.read_csv(source);ky=25 if name=="ctt_eg"else 20
   fx=freq(d.score[d.form=="X"],20);fy=freq(d.score[d.form=="Y"],ky)
   np.testing.assert_array_equal(fx,ref["fx"]);np.testing.assert_array_equal(fy,ref["fy"])
   est=eg_linear_see(fx,fy);point=equate_groups(fx,fy,"linear")
   se=float(np.max(abs(est-ref["SEE"])));delta=float(np.max(abs(point["yx"]-ref["yx"])))
   report["fixtures"][name]=dict(passed=se<=1e-9 and delta<=1e-9,SEE_max=se,point_max=delta,rows=len(est),
     input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sample_sizes=[int(fx.sum()),int(fy.sum())])
  report.update(passed=all(v["passed"]for v in report["fixtures"].values()),seconds=time.perf_counter()-start)
  return report
if __name__=="__main__":
 try:r=run()
 except Exception as e:r=dict(passed=False,failure=type(e).__name__,diagnostic=str(e)[:1500],item_calibrations=0,Monte_Carlo=0)
 print("B3_SEE_EVIDENCE="+json.dumps(r,allow_nan=False))
