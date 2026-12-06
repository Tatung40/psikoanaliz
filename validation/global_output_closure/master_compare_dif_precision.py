import json
from pathlib import Path
import numpy as np
p=Path("validation-output/master/dif_precision");r=json.loads((p/"R_RAW.json").read_text());relative=gap=oldgap=0.;fail=[]
for i,z in enumerate(r["rows"]):
 n,l0,b,a=(z[k]for k in("N","LL_null","LL_restricted","LL_full"));den=-np.expm1(2*l0/n);v=-np.expm1(2*(l0-a)/n)/den;d=np.exp(2*(l0-b)/n)*(-np.expm1(2*(b-a)/n))/den
 for value,key in((v,"R2"),(d,"delta_R2")):
  error=abs(float(value)-z[key]);gap=max(gap,error);rel=error/max(abs(z[key]),1e-300);relative=max(relative,rel)
  if error>1e-300+1e-12*abs(z[key]):fail.append(dict(case=i,field=key,difference=error,relative=rel))
 oldden=1-np.exp(2*l0/n)
 if oldden>0:oldgap=max(oldgap,abs(float((1-np.exp(2*(l0-a)/n))/oldden)-z["R2"]))
result=dict(passed=not fail,cases=len(r["rows"]),max_absolute=gap,max_relative=relative,old_formula_max_R2_gap=oldgap,R_CPU=r["CPU_seconds"],Rmpfr=r["version"],fits=0,MC=0,failed=fail)
(p/"COMPARISON.json").write_text(json.dumps(result,indent=2));print("MASTER_DIF_PRECISION="+json.dumps(result));assert result["passed"]
