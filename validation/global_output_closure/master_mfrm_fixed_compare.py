import json
from pathlib import Path
import numpy as np
from core import mfrm as M
import pandas as pd
root=Path("validation-output/master/mfrm_fixed");p=json.loads((root/"Native_INFORMATION.json").read_text());r=json.loads((root/"R_INFORMATION.json").read_text());cfg=json.loads((root/"POINT.json").read_text())
assert r["passed"]and p["GH61"]["preflight"]
V=np.asarray(r["covariance"]);P=np.asarray(p["GH61"]["covariance"]);s=np.sqrt(np.diag(V));sd=float(np.max(abs(np.sqrt(np.diag(P))-s)));cov=float(np.max(abs(P-V)/np.outer(s,s)))
gates=dict(SE=bool(np.all(abs(np.sqrt(np.diag(P))-s)<=1e-5+.001*s)),covariance=cov<=.001,center=r["center_drift"]<=1e-12,Jacobian=r["Jacobian_gap"]<=1e-8,score=r["score"]<=1e-5,condition=r["condition"]<=1e8,Richardson=r["stability"]<=.001,Schur=r["Schur_gap"]<=1e-10,old_likelihood=r["old_likelihood_gap"]<=1e-5)
t=json.loads((root/"Native_TOTALS.json").read_text());u=json.loads((root/"R_TOTALS.json").read_text());thetamax=float(np.max(abs(np.array(t["EAP"])-u["EAP"])));SDmax=float(np.max(abs(np.array(t["SD"])-u["SD"])));wmax=float(np.max(abs(np.array(t["WLE"])-u["WLE"])));wse=float(np.max(abs(np.array(t["WLE_SE"])-u["WLE_SE"])))
scoregates=dict(EAP=thetamax<=.001,SD=bool(np.all(abs(np.array(t["SD"])-u["SD"])<=1e-5+.001*np.abs(u["SD"]))),quadrature=max(t["quadrature"],u["quadrature"])<=1e-6,WLE=wmax<=1e-4,WLE_SE=wse<=1e-4,KKT=u["WLE_KKT"]<=1e-5)
result=dict(information_passed=all(gates.values()),information_gates=gates,SE_max=sd,standardized_covariance_max=cov,conditional_scores_passed=all(scoregates.values()),conditional_score_gates=scoregates,EAP_max=thetamax,EAP_SD_max=SDmax,WLE_max=wmax,WLE_SE_max=wse,Schur_gap=r["Schur_gap"],conditional_block_difference=r["conditional_block_difference"],TAM_uniform_compatibility=p["TAM_uniform61"],Native_CPU=json.loads((root/"NATIVE_TIMING.json").read_text())["CPU_seconds"],R_CPU=json.loads((root/"R_TIMING.json").read_text())["CPU_seconds"],itemfits=0,MC=0,scope="Original archived mfrmr0.2.4 GH61 four-facet stationary point; does not certify TAM convergence or unrestricted new calibration",new_person_rows_in_Git=0)
(root/"COMPARISON.json").write_text(json.dumps(result,indent=2));print("MASTER_MFRM_ARCHIVED="+json.dumps(result))
