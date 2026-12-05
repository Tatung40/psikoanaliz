import json,time,subprocess,traceback,shutil
from pathlib import Path
import numpy as np,pandas as pd,mirt
from mirt.results.fit_result import FitResult
root=Path("validation-output/mega/univariate");records={}
for case in("PCM","NRM"):
 d=root/("partial_"+case+"_ML");r=dict(passed=False,scientific_item_calibrations=0)
 try:
  cfg=json.loads((d/"CONFIG.json").read_text());old=json.loads((d/"COMPARISON.json").read_text());assert old["passed"]
  sub=d/"EAP";sub.mkdir(exist_ok=True)
  for f in("CONFIG.json","Python_INFORMATION.json","integration.csv","data.csv"):shutil.copyfile(d/f,sub/f)
  fit=FitResult.from_dict(json.loads((d/"NATIVE_FIT.json").read_text()));x=pd.read_csv(d/"data.csv").to_numpy()
  out=[]
  for n in(121,241,481):
   z=mirt.fscores(fit,x,method="EAP",n_quadpts=n,person_ids=list(range(len(x))));out.append(np.column_stack((np.asarray(z.theta).ravel(),np.asarray(z.standard_error).ravel())))
  delta=min(float(np.max(abs(out[1]-out[0]))),float(np.max(abs(out[1]-out[2]))));assert delta<=1e-6
  (sub/"Python_EAP_RAW.json").write_text(json.dumps(dict(values=out[1].tolist(),quadrature_delta=delta))+"\n")
  remaining=min(300,1796491584-time.time());assert remaining>0
  with(sub/"R_EAP.log").open("w")as log:subprocess.run(["Rscript","validation/mega_scientific_closure/partial_poly_EAP.R",str(sub)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining)
  r.update(raw_completed=True,Python_quadrature_delta=delta)
 except Exception:r["error"]=traceback.format_exc()
 records[case]=r
(root/"EAP_EXECUTIONS.json").write_text(json.dumps(records,indent=2)+"\n");print("MEGA_EAP_EXECUTIONS="+json.dumps(records))
