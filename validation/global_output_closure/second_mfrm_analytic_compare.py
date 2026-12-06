import json
from pathlib import Path
import numpy as np
d=Path("validation-output/master/second_mfrm_pilot");p=json.loads((d/"PYTHON_RAW.json").read_text());r=json.loads((d/"R_ANALYTIC_RAW.json").read_text());V=np.array(r["covariance"]);S=np.sqrt(np.diag(V));C=np.array(p["covariance"]);sd=abs(np.sqrt(np.diag(C))-S);cov=float(np.max(abs(C-V)/np.outer(S,S)))
gates=dict(Native=p["passed"],R=r["passed"],SE=bool(np.all(sd<=1e-5+.001*S)),stdcov=cov<=.001)
res=dict(passed=all(gates.values()),gates=gates,max_SE=float(sd.max()),max_stdcov=cov,Native_CPU=p["generation_and_native_CPU"],R_CPU=r["CPU_seconds"],Native_calibrations=0,Native_calibrations_reused=1,R_calibrations=0,R_calibrations_reused=1,MC=0,full_joint_latent_nuisance=True,not_TAM_equivalence=True)
(d/"COMPARISON.json").write_text(json.dumps(res,indent=2));print("SECOND_MFRM_COMPARISON="+json.dumps(res));assert res["passed"]
