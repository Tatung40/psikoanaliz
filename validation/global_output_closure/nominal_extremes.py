"""Actual production NRM extreme modes vs independent R likelihood optimization."""
import json,sys
from pathlib import Path
import numpy as np
from tests.test_polytomous_person_methods import archive
from core.irt_polytomous_methods import person_scores
from core.irt_binary_methods import _objective
def run(root):
 r=json.loads((Path(root)/"R_nominal_extremes.json").read_text());_,out,x,_=archive("NRM")
 actual=person_scores(out,x,method="MLE");rows=[]
 for ref in r["rows"]:
  n=ref["row"]-1;t=float(actual.iloc[n]["Yetenek (θ)"]);se=float(actual.iloc[n]["SH (θ)"])
  objective=-float(_objective(out.fit.model,x[n:n+1],np.array([t]),"ML")[0])
  record=dict(row=ref["row"],R=ref,Python_theta=t,Python_uncertainty=se,theta_difference=abs(t-ref["theta"]),SE_difference=abs(se-ref["uncertainty"]),objective_difference=abs(objective-ref["objective"]),Python_KKT=abs(float(actual.iloc[n]["KKT artık"])))
  record["passed"]=bool(np.isfinite([t,se]).all()and record["theta_difference"]<=1e-3 and record["SE_difference"]<=1e-5+1e-3*abs(ref["uncertainty"]) and record["objective_difference"]<=1e-8 and record["Python_KKT"]<=1e-5 and abs(ref["gradient"])<=1e-5 and ref["derivative_step_difference"]<=1e-6 and ref["observed_curvature"]>0 and ref["expected_information"]>0 and ref["interior"] and ref["endpoints_worse"])
  rows.append(record)
 result=dict(report=dict(passed=all(z["passed"]for z in rows),rows=rows,R=r,item_calibrations=0,Monte_Carlo=0,scope="Two complete uniform-label NRM patterns at the same frozen coefficients; not ordinal extreme-score semantics",original_R_fscores="ORIGINAL_EVIDENCE.json retains incorrect ordinal-extreme +/-Inf shortcut outputs; not relabelled PASS"))
 path=Path(__file__).with_name("NRM_EXTREME_MLE.json");path.write_text(json.dumps(result,allow_nan=False))
 print("NOMINAL_ARCHIVE="+json.dumps(result,allow_nan=False))
 if not result["report"]["passed"]:raise SystemExit("NRM extreme-mode reference did not pass original gates")
if __name__=="__main__":run(sys.argv[1])
