import io,json,shutil
from pathlib import Path
import numpy as np,pandas as pd
from validation.global_output_batch2.mirt_wle_kernel import estimate
old=json.loads(Path("validation/global_output_batch2/WLE_FAILED_REFERENCE.json").read_text());root=Path("validation-output/master/port_wle");root.mkdir(parents=True,exist_ok=True)
assert all(v["private_response_rows"]==0 and v["synthetic_formula_mismatches"]==0 for v in old["data_origin_attestation"]["verified"])
shutil.copytree("validation-output/master/native_wle/M255_native_partial",root/"M255_native_partial",dirs_exist_ok=True)
for name in ("EFA_R_fixed_complete","EFA_native_complete","EFA_native_partial"):
 d=root/name;(d/"evaluate_saved").mkdir(parents=True,exist_ok=True)
 cfg=json.loads(old["files"]["EFA_fixed/settings.json"]);meta=json.loads(old["files"]["EFA_fixed/evaluate_saved/metadata.json"])
 x=pd.read_csv(io.StringIO(old["files"]["EFA_fixed/data.csv"]));y=x.to_numpy(float).copy()
 if name.endswith("partial"):y[:,[0,1,2]]=np.nan
 x.to_csv(d/"data.csv",index=False);pd.DataFrame(y,columns=x.columns).to_csv(d/"responses.csv",index=False)
 (d/"settings.json").write_text(json.dumps(cfg));(d/"evaluate_saved/metadata.json").write_text(json.dumps(meta))
 if name.startswith("EFA_R"):
  (d/"evaluate_saved/parameters.csv").write_text(old["files"]["EFA_fixed/evaluate_saved/parameters.csv"]);(d/"Python.json").write_text(old["files"]["EFA_fixed/Python.json"])
 else:
  fit=json.loads(old["files"]["EFA_fixed/Python/fit.json"]);a=np.asarray(fit["parameters"]["discrimination"]);b=np.asarray(fit["parameters"]["steps"])
  pd.DataFrame(np.c_[a,-a.sum(1)[:,None]*b],columns=["a1","a2","d1","d2","d3","d4"]).to_csv(d/"evaluate_saved/parameters.csv",index=False,float_format="%.17g")
  rows=[]
  for yy in y:
   z=estimate(yy,a,b);rows.append({k:(v.tolist()if isinstance(v,np.ndarray)else v)for k,v in z.items()})
  (d/"Python.json").write_text(json.dumps(rows,allow_nan=False))
