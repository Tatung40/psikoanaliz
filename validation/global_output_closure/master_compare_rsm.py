"""Compare only after raw upload. Failures persist; no reference reruns."""
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from core.irt_observed_total import rsm_total_grid
from core.irt_rsm import category_log_probs
ROOT=Path(__file__).resolve().parents[2];out=ROOT/"validation-output/master/rsm";start=time.process_time()
cfg=json.loads((out/"point.json").read_text());raw=json.loads((out/"R_RAW.json").read_text())
b=np.asarray(cfg["delta"])[:,None]+np.asarray(cfg["tau"])[None,:];masks=list(range(1,255))
a=rsm_total_grid(b,cfg["sigma"],masks,241);fine=rsm_total_grid(b,cfg["sigma"],masks,481)
r=pd.read_csv(out/"R_FINE.csv");max_theta=max_sd=max_mass=max_q=0.
for mask,rows in r.groupby("mask",sort=True):
 mask=int(mask);v=a[mask];vv=fine[mask]
 max_theta=max(max_theta,float(np.max(abs(v["theta"]-rows.theta.to_numpy()))))
 max_sd=max(max_sd,float(np.max(abs(v["SD"]-rows.SD.to_numpy()))))
 max_mass=max(max_mass,float(np.max(abs(v["mass"]-rows.mass.to_numpy()))))
 max_q=max(max_q,float(np.max(abs(v["theta"]-vv["theta"]))),float(np.max(abs(v["SD"]-vv["SD"]))))
p=np.exp(category_log_probs(np.asarray(raw["theta_grid"]),b))
pr=np.stack([np.asarray(v)for v in raw["probability"]],axis=1)
gap=float(np.max(abs(p-pr)))
gates=dict(center=raw["parameter_drift"]<=1e-12,probability=gap<=1e-10,theta=max_theta<=.001,SD=max_sd<=1e-5,Python_quadrature=max_q<=1e-6,R_quadrature=raw["quadrature_delta"]<=1e-6,all_masks=len(a)==254,no_calibration=raw["item_calibrations"]==0)
result=dict(passed=bool(all(gates.values())),gates={k:bool(v)for k,v in gates.items()},max_theta=max_theta,max_SD=max_sd,max_mass=max_mass,max_probability=gap,Python_quadrature=max_q,R_quadrature=raw["quadrature_delta"],masks=254,mathematical_total_rows=len(r),Python_CPU=time.process_time()-start,R_CPU=raw["CPU_seconds"],scientific_item_calibrations=0,Monte_Carlo=0,scope="Known frozen RSM coefficients, observed-mask total score; no frequentist coverage or pattern-EAP claim")
(out/"COMPARISON.json").write_text(json.dumps(result,indent=2))
print("MASTER_RSM_RESULT="+json.dumps(result))
if not result["passed"]:raise SystemExit("Original RSM gates failed; preserve raw, no activation.")
