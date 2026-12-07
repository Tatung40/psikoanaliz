import json,time
from pathlib import Path
import numpy as np,pandas as pd
from core.irt_observed_total import rsm_total_grid
from validation.global_output_closure.second_mfrm_person_kernel import warm
root=Path("validation-output/master/second_mfrm_scoring");start=time.process_time()
assert json.loads(Path("validation/global_output_closure/MASTER_SECOND_MFRM_BOUNDED_NEWTON_EVIDENCE.json").read_text())["proof"]["passed"]
for case in("three_complete","three_missing","four_complete","four_missing"):
 d=root/case;p=json.loads((d/"PYTHON_RAW.json").read_text());v=np.array(p["center"]);X=np.loadtxt(d/"design.csv",delimiter=",");x=pd.read_csv(d/"data.csv",header=None).to_numpy(float);K=3;D=X.shape[1];tau=np.r_[v[D:D+2],-v[D:D+2].sum()];eta=X@v[:D];mu=v[-2];variance=np.exp(v[-1]);masks=sorted(set((np.isfinite(x)@(2**np.arange(x.shape[1]))).tolist()));assert all(m>0 for m in masks)
 steps=eta[:,None]+tau[None,:]-mu;fine=rsm_total_grid(steps,np.sqrt(variance),masks,481);coarse=rsm_total_grid(steps,np.sqrt(variance),masks,241)
 records={}
 for mask in masks:
  f=fine[mask];c=coarse[mask];w=warm(eta,tau,mask)
  records[str(mask)]=dict(totals=w["totals"].tolist(),EAP=(f["theta"]+mu).tolist(),SD=f["SD"].tolist(),WLE=w["theta"].tolist(),SE=w["SE"].tolist(),Warm_score=float(np.max(abs(w["score"]))),Native_sensitivity=float(max(np.max(abs(f["theta"]-c["theta"])),np.max(abs(f["SD"]-c["SD"])))))
 point=dict(eta=eta.tolist(),tau=tau.tolist(),mean=mu,variance=variance,masks=masks,reference_kind="ALL_MATHEMATICAL_TOTALS_NOT_PARTICIPANTS")
 (d/"SCORING_POINT.json").write_text(json.dumps(point));(d/"NATIVE_SCORING_RAW.json").write_text(json.dumps(dict(records=records,calibrations=0,MC=0)))
print("SECOND_MFRM_SCORING_NATIVE_CPU="+str(time.process_time()-start),flush=True)
(root/"NATIVE_CPU.json").write_text(json.dumps(dict(CPU_seconds=time.process_time()-start,calibrations=0,MC=0)))
