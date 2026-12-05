"""Reuse saved Native fits/information. One independent EM per eligible ML profile."""
import concurrent.futures,json,shutil,subprocess,time,traceback
from pathlib import Path
root=Path("validation-output/mega/univariate")
def one(name):
 d=root/name;began=time.perf_counter();rec=dict(case=name,new_native_calibrations=0,R_reference_attempted=False,new_R_calibrations=0)
 try:
  old=json.loads((d/"NATIVE_EXECUTION.json").read_text());P=json.loads((d/"Python_INFORMATION.json").read_text());cfg=json.loads((d/"CONFIG.json").read_text())
  assert old["converged"]and P["preflight"]and cfg["estimation"]=="ML","Original Native prerequisite failed"
  import pandas as pd,numpy as np
  data=pd.read_csv(d/"data.csv");assert np.array_equal(data.isna().to_numpy(),np.asarray(cfg["mask"],bool))
  hist=d/"ORIGINAL";hist.mkdir(exist_ok=True)
  for f in list(d.iterdir()):
   if f.is_file()and(f.name.startswith("R_")or f.name=="COMPARISON.json"):
    shutil.copy2(f,hist/f.name);f.unlink()
  rec.update(R_reference_attempted=True,new_R_calibrations=1)
  with(d/"R_EM_REFERENCE.log").open("w")as log:
   subprocess.run(["Rscript","validation/mega_scientific_closure_ii/em_reference.R",str(d)],timeout=900,check=True,stdout=log,stderr=subprocess.STDOUT)
 except Exception:rec["error"]=traceback.format_exc()
 rec["seconds"]=time.perf_counter()-began;(d/"MEGAII_EXECUTION.json").write_text(json.dumps(rec,indent=2)+"\n");return rec
with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
 rows=list(pool.map(one,("partial_GRM_ML","partial_3PL_ML")))
(root/"MEGAII_EXECUTIONS.json").write_text(json.dumps(rows,indent=2)+"\n")
print("MEGAII_B_EXECUTION="+json.dumps(rows))
