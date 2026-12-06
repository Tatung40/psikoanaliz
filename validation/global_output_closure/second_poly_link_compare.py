import json,sys
from pathlib import Path
import numpy as np
root=Path("validation-output/master/second_poly_link")/sys.argv[1];p=json.loads((root/"PYTHON_CURVE_RAW.json").read_text());r=json.loads((root/"R_CURVE_RAW.json").read_text());results={}
forms={}
for form in("X","Y"):
 a=json.loads((root/form/"Python_INFORMATION.json").read_text());b=json.loads((root/form/"R_FIXED_INFORMATION.json").read_text());C=np.array(b["covariance"]);S=np.sqrt(np.diag(C));sd=float(np.max(abs(np.sqrt(np.diag(a["covariance"]))-S)));cv=float(np.max(abs(np.array(a["covariance"])-C)/np.outer(S,S)))
 forms[form]=dict(passed=bool(a["preflight"]and b["passed"]and np.all(abs(np.sqrt(np.diag(a["covariance"]))-S)<=1e-5+.001*S)and cv<=.001),max_SE=sd,max_stdcov=cv)
for m in("HB","SL"):
 a=p["methods"][m];b=r["methods"][m];S=np.array(b["SE"]);d=dict(AB=float(np.max(abs(np.array(a["AB"])-b["AB"]))),SE=float(np.max(abs(np.array(a["SE"])-S))),stdcov=float(np.max(abs(np.array(a["covariance"])-b["covariance"])/np.outer(S,S))),Jacobian=float(np.max(abs(np.array(a["Jacobian"])-b["Jacobian"]))))
 gates=dict(Native=a["passed"],R=b["passed"],forms=all(x["passed"]for x in forms.values()),AB=d["AB"]<=1e-5,SE=bool(np.all(abs(np.array(a["SE"])-S)<=1e-5+.001*S)),stdcov=d["stdcov"]<=.001,Jacobian=d["Jacobian"]<=1e-8)
 results[m]=dict(passed=all(gates.values()),gates=gates,max_differences=d)
res=dict(passed=all(x["passed"]for x in results.values()),model=sys.argv[1],forms=forms,methods=results,Native_CPU=p["CPU_seconds"],R_CPU=r["CPU_seconds"],new_Native_calibrations=2,new_R_calibrations=0,MC=0,no_CI_SEE_claim=True)
(root/"COMPARISON.json").write_text(json.dumps(res,indent=2));print("SECOND_POLY_LINK_COMPARISON="+json.dumps(res),flush=True);assert res["passed"]
