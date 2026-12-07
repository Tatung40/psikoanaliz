"""New matched Native-center scoring; never item calibration or old-R-center repetition."""
import io,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from validation.global_output_batch2.mirt_wle_kernel import estimate
old=json.loads(Path("validation/global_output_batch2/WLE_FAILED_REFERENCE.json").read_text())
assert all(v["private_response_rows"]==0 and v["synthetic_formula_mismatches"]==0 for v in old["data_origin_attestation"]["verified"])
fit=json.loads(old["files"]["M255_fixed/Python/fit.json"]);a=np.asarray(fit["parameters"]["discrimination"]);b=np.asarray(fit["parameters"]["steps"])
meta=json.loads(old["files"]["M255_fixed/evaluate_saved/metadata.json"]);meta["covariance"]=fit["latent_covariance"]
cfg=json.loads(old["files"]["M255_fixed/settings.json"]);x=np.array([[(n*(i+1)+i*i+n//5)%5 for i in range(10)]for n in range(32)],float)
assert np.array_equal(x,pd.read_csv(io.StringIO(old["files"]["M255_fixed/data.csv"])).to_numpy())
root=Path("validation-output/master/native_wle")
for name in ("M255_native_complete","M255_native_partial"):
 d=root/name;(d/"evaluate_saved").mkdir(parents=True,exist_ok=True)
 y=x.copy()
 if name.endswith("partial"):y[:,[0,5]]=np.nan
 pd.DataFrame(x,columns=cfg["items"]).to_csv(d/"data.csv",index=False)
 pd.DataFrame(y,columns=cfg["items"]).to_csv(d/"responses.csv",index=False)
 pd.DataFrame(np.c_[a,-a.sum(1)[:,None]*b],columns=["a1","a2","d1","d2","d3","d4"]).to_csv(d/"evaluate_saved/parameters.csv",index=False,float_format="%.17g")
 (d/"settings.json").write_text(json.dumps(cfg));(d/"evaluate_saved/metadata.json").write_text(json.dumps(meta))
 rows=[]
 for yy in y:
  z=estimate(yy,a,b)
  rows.append({k:(v.tolist()if isinstance(v,np.ndarray)else v)for k,v in z.items()})
 (d/"Python.json").write_text(json.dumps(rows,allow_nan=False))
