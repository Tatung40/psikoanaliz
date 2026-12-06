import json
from pathlib import Path
import numpy as np
from scipy.stats import f
p=Path("validation-output/master/feldt");r=json.loads((p/"R_RAW.json").read_text());gap=old=0.
for row in r["rows"]:
 a,n,k,c=(row[x]for x in("alpha","N","k","level"));d1=n-1;d2=(n-1)*(k-1);q=(1-c)/2
 correct=[1-(1-a)*f.ppf(1-q,d1,d2),1-(1-a)*f.ppf(q,d1,d2)];wrong=[1-(1-a)*f.ppf(1-q,d2,d1),1-(1-a)*f.ppf(q,d2,d1)]
 gap=max(gap,float(np.max(abs(np.array(correct)-[row["lower"],row["upper"]]))));old=max(old,float(np.max(abs(np.array(wrong)-[row["lower"],row["upper"]]))))
d=dict(passed=gap<=1e-12,cases=len(r["rows"]),endpoint_max=gap,old_formula_max_difference=old,R_CPU=r["CPU_seconds"],calibrations=0,MC=0,coverage_claim="Only numerical Feldt formula; parallel-normal assumptions and positivity/refusal gates remain explicit.")
(p/"COMPARISON.json").write_text(json.dumps(d,indent=2));print("MASTER_FELDT="+json.dumps(d));assert d["passed"]and old>1e-6
