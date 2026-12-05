"""Offline after raw persistence; each failed profile is preserved, not optimized."""
import json,traceback
from pathlib import Path
import numpy as np
from validation.mega_scientific_closure.see_kernel import bootstrap_see,kernel_see
root=Path("validation-output/mega/A");models={}
for name in("SG_linear","EG_equipercentile","SG_equipercentile","kernel_SG","kernel_NEAT"):
 rec=dict(passed=False)
 try:
  r=json.loads((root/(name+".json")).read_text())
  if "error"in r:raise ValueError(r["error"])
  if not name.startswith("kernel"):
   a,se=bootstrap_see(r["draws"],r["design"],r["type"]);R=np.asarray(r["point_draws"]);gap=float(np.max(abs(a-R.T)));sg=float(np.max(abs(se-np.asarray(r["SEE"]))))
   gates=dict(paired_point=gap<=1e-8,SEE=sg<=1e-9,draw_count=len(a)==64)
   rec.update(point_max=gap,SEE_max=sg,gates=gates,passed=all(gates.values()))
  else:
   design="SG"if name=="kernel_SG"else"NEAT_CE";P=np.asarray(r["P"]);Q=None if r["Q"]is None else np.asarray(r["Q"]);fixed=dict(eqYx=r["point"],h=r["h"])
   if Q is not None:fixed["eAx"]=r["eAx"]
   _,f=kernel_see(design,P,Q,equating=fixed);e,se=kernel_see(design,P,Q);s=np.asarray(r["SEE"]);gap=float(np.max(abs(se-s)));fg=float(np.max(abs(f-s)));pg=float(np.max(abs(e["eqYx"]-r["point"])));hg=max(abs(e["h"][k]-r["h"][k])for k in e["h"])
   gates=dict(fixed_SEE=fg<=1e-10,SEE=bool(np.all(abs(se-s)<=1e-6+1e-5*abs(s))),point=pg<=1e-5,bandwidth=hg<=1e-6);rec.update(passed=all(gates.values()),gates=gates,SEE_max=gap,fixed_SEE_max=fg,point_max=pg,bandwidth_max=hg)
 except Exception:rec["error"]=traceback.format_exc()
 models[name]=rec
(root/"COMPARISON.json").write_text(json.dumps(dict(models=models,scientific_item_calibrations=0,coverage_MC=0,bootstrap_reps_per_profile=64),indent=2)+"\n")
print("MEGA_A="+json.dumps(models))
