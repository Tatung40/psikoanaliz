
import json,time
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,softmax
root=Path("validation-output/megaIII/exact");p=json.loads((root/"point.json").read_text());r=json.loads((root/"R_RAW_EXACT_INTERVALS.json").read_text());t=time.process_time()
def distribution(theta,b,tau):
 out=np.ones(1);step=np.r_[0,np.cumsum(tau)]
 for item in b:out=np.convolve(out,softmax(np.arange(len(step))*(theta-item)-step))
 return out
def evaluate(b,tau,ref):
 m=len(b)*len(tau);limits=[]
 for score in range(m+1):
  lo=-np.inf if score==0 else brentq(lambda theta:sum(distribution(theta,b,tau)[score:])-.025,-64,64,xtol=1e-12)
  hi=np.inf if score==m else brentq(lambda theta:sum(distribution(theta,b,tau)[:score+1])-.025,-64,64,xtol=1e-12)
  limits.append([lo,hi])
 limits=np.asarray(limits);other=np.asarray([[z["lower"]if z["lower"]is not None else -np.inf,z["upper"]if z["upper"]is not None else np.inf]for z in ref["intervals"]])
 assert np.array_equal(np.isfinite(limits),np.isfinite(other))
 finite=np.isfinite(limits);difference=float(np.max(abs(limits[finite]-other[finite])))
 grid=np.linspace(-6,6,61);pr=np.array([distribution(v,b,tau)for v in grid]);gap=float(np.max(abs(pr-np.array(ref["probabilities"]))))
 cov=[sum(q[(limits[:,0]<=theta)&(theta<=limits[:,1])])for theta,q in zip(grid,pr)]
 assert difference<=1e-8 and gap<=1e-10 and min(cov)>=.95-1e-12
 return dict(passed=True,endpoint_max=difference,probability_max=gap,grid_min_conditional_coverage=min(cov),all_theta_coverage_basis="Exact discrete-tail inversion proof, not finite grid or Monte Carlo",known_items_only=True)
out={k:evaluate(p["delta"]if k=="complete_RSM"else p["delta"][:7],p["tau"],r[k])for k in ("complete_RSM","partial_known_mask_RSM")}
b=evaluate(np.zeros(10),np.zeros(1),{"intervals":r["binary_CP"],"probabilities":r["binary_probability"]})
b["reference"]="stats::binom.test Clopper-Pearson under equal known Rasch difficulties";out["binary_CP"]=b
out.update(R_timing=r["timing"],Python_CPU_seconds=time.process_time()-t,new_inferential_inventory_cells=0,scope_refusal="Historical MAP/MLE/EAPsum cells require repeated-calibration coverage, not known-item conditional inversion; no method/estimand relabel.")
(root/"AGGREGATE.json").write_text(json.dumps(out,indent=2,allow_nan=False));print("MEGAIII_EXACT_AGGREGATE="+json.dumps(out,allow_nan=False))
