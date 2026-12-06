import json,math
from pathlib import Path
out=Path("validation-output/master/dif_precision");out.mkdir(parents=True,exist_ok=True)
rows=[]
for n in(80,1000,1e6,1e12,1e16):
 for frac in(1/n,.1,.5):
  events=round(n*frac);p=events/n;ll0=events*math.log(p)+(n-events)*math.log1p(-p)
  for fraction in(0.,.5,.9):
   base=ll0*(1-fraction)
   for change in(0.,1e-12,1e-8,.01,1.):
    full=base+min(change,-base/4);rows.append(dict(N=n,LL_null=ll0,LL_restricted=base,LL_full=full))
(out/"INPUT.json").write_text(json.dumps(rows,indent=2))
