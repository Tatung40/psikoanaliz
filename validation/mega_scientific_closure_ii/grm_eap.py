"""Mathematical patterns only; no participant records or item calibration."""
import json,subprocess,time,traceback
from pathlib import Path
import numpy as np,pandas as pd,mirt
from mirt.results.fit_result import FitResult
source=Path("validation-output/eap-source/partial_GRM_ML");d=Path("validation-output/megaII/GRM_EAP");d.mkdir(parents=True,exist_ok=True)
def save(name,obj):(d/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
start=time.perf_counter()
try:
 cfg=json.loads((source/"CONFIG.json").read_text());assert cfg["case"]=="GRM"and cfg["estimation"]=="ML"
 fit=FitResult.from_dict(json.loads((source/"NATIVE_FIT.json").read_text()))
 J=cfg["J"];patterns=np.array([[(i//(4**(j%3)))%4 for j in range(J)]for i in range(32)],float)
 extremes=np.array([[0]*J,[3]*J],float)
 partial=np.array([[(j+k)%4 for j in range(J)]for k in range(4)],float)
 for k in range(4):partial[k,:k+1]=np.nan
 x=np.vstack((patterns,extremes,partial,np.full((1,J),np.nan)))
 cfg["mask"]=np.isnan(x).astype(int).tolist();cfg["synthetic_diagnostic_rows"]=len(x);cfg["fixture"]="Deterministic mathematical base4 patterns, not participant data"
 save("CONFIG.json",cfg);pd.DataFrame(x,columns=fit.model.item_names).to_csv(d/"data.csv",index=False)
 for name in("Python_INFORMATION.json","integration.csv"):(d/name).write_bytes((source/name).read_bytes())
 rows=np.flatnonzero(np.isfinite(x).any(1));results=[]
 for q in(121,241,481):
  z=mirt.fscores(fit,x[rows],method="EAP",n_quadpts=q,person_ids=rows.tolist())
  assert list(z.person_ids)==rows.tolist();results.append(np.column_stack((np.asarray(z.theta).ravel(),np.asarray(z.standard_error).ravel())))
 delta=max(float(np.max(abs(results[1]-results[0]))),float(np.max(abs(results[1]-results[2]))));assert delta<=1e-6
 values=np.full((len(x),2),np.nan);values[rows]=results[1]
 save("Python_EAP_RAW.json",dict(values=[[None if not np.isfinite(y)else float(y)for y in row]for row in values],quadrature_delta=delta,synthetic_patterns_only=True,blank_suppressed=True))
 with(d/"R_EAP.log").open("w")as log:subprocess.run(["Rscript","validation/mega_scientific_closure/partial_poly_EAP.R",str(d)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(.1,300-(time.perf_counter()-start)))
 save("EXECUTION.json",dict(raw_completed=True,seconds=time.perf_counter()-start,new_item_calibrations=0,Monte_Carlo=0))
except Exception:save("EXECUTION.json",dict(raw_completed=False,error=traceback.format_exc(),seconds=time.perf_counter()-start,new_item_calibrations=0,Monte_Carlo=0))
