"""Frozen-table Pearson/score identity; no item fitting or person scoring."""
import base64,hashlib,io,json,time,zlib
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from core.irt_nominal_fit import nominal_g2
ROOT=Path.cwd();OUT=ROOT/"validation-output/four-numerical/NRM";OUT.mkdir(parents=True,exist_ok=True)
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
def restore_inputs():
 e=json.loads((ROOT/"validation/evidence/r_polytomous.json").read_text())
 case=next(c for c in e["cases"]if c["model"]=="NRM")
 data=zlib.decompress(base64.b64decode(case["data"]["zlib_base64"]))
 raw=zlib.decompress(base64.b64decode(case["R_raw"]["zlib_base64"]))
 assert hashlib.sha256(data).hexdigest()==case["data"]["sha256"]
 assert hashlib.sha256(raw).hexdigest()==case["R_raw"]["sha256"]
 archived=json.loads(raw);assert archived["converged"]
 x=pd.read_csv(io.BytesIO(data));theta=np.asarray(archived["eap"],float)
 (OUT/"data.csv").write_bytes(data);pd.DataFrame(dict(theta=theta)).to_csv(OUT/"scores.csv",index=False)
 save("input.json",dict(coef=archived["coef"],data_sha256=case["data"]["sha256"],frozen_EAP_source=case["R_raw"]["sha256"]))
 return case,x,theta
def run():
 start=time.process_time()
 case,x,theta=restore_inputs()
 params=case["R_parameters"];masks={k:np.ones(np.asarray(v).shape,bool)for k,v in params.items()}
 for a in masks.values():a[:,0]=False
 model=FitResult.from_dict(dict(model=dict(name="NRM",n_items=8,n_factors=1,item_names=list(x),n_categories=[4]*8,free_parameter_masks={k:a.tolist()for k,a in masks.items()}),parameters=params,log_likelihood=0,aic=0,bic=0,n_parameters=48,n_observations=300,converged=False,n_iterations=0)).model
 proof=json.loads((ROOT/"validation/global_output_batch4/EVIDENCE.json").read_text())["nominal"]
 report=dict(new_calibrations=0,new_scoring=0,p_values_certified=False,cases={})
 for cond in("complete","partial"):
  xx=x.to_numpy(float).copy()
  if cond=="partial":xx[(np.arange(xx.size).reshape(xx.shape)+1)%17==0]=np.nan
  g2,tables=nominal_g2(xx,theta,model.probability)
  assert max(abs(g2-np.asarray(proof[cond]["Python_G2"])))<=1e-8
  assert [[z["N"]for z in item]for item in tables]==proof[cond]["group_counts"]
  values=[];identity=0.
  for item in tables:
   total=0.
   for tab in item:
    O=np.asarray(tab["Observed"],float);E=np.asarray(tab["Expected"],float);n=tab["N"]
    assert np.all(E>0)and abs(O.sum()-E.sum())<=1e-10
    p=E/n;r=O-E;inv=(np.diag(1/p[1:])+np.ones((3,3))/p[0])/n
    score=float(r[1:]@inv@r[1:]);pearson=float(np.sum(r*r/E))
    identity=max(identity,abs(score-pearson));total+=pearson
   values.append(total)
  permutation_gap=0.
  for perm in((2,0,3,1),(3,2,1,0)):
   perm=np.asarray(perm);swapped=xx.copy();use=np.isfinite(swapped);swapped[use]=np.argsort(perm)[swapped[use].astype(int)]
   _,pt=nominal_g2(swapped,theta,lambda z:model.probability(z)[:,:,perm])
   pv=[sum(float(np.sum((np.asarray(t["Observed"])-np.asarray(t["Expected"]))**2/np.asarray(t["Expected"])))for t in item)for item in pt]
   permutation_gap=max(permutation_gap,max(abs(np.asarray(values)-pv)))
  assert identity<=1e-8 and permutation_gap<=1e-8
  report["cases"][cond]=dict(X2=values,score_identity_gap=identity,permutation_gap=permutation_gap,group_counts=proof[cond]["group_counts"],G2_archive_gap=float(max(abs(g2-np.asarray(proof[cond]["Python_G2"])))) )
  save("O_E_"+cond+".json",tables)
 report["CPU_seconds"]=time.process_time()-start
 save("PYTHON_RAW.json",report)
if __name__=="__main__":run()
