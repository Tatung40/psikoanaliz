"""Lightweight math/failure-integrity checks; no calibration or R execution."""
import json
from pathlib import Path
import numpy as np
from core import irt_rsm as R
ROOT=Path(__file__).resolve().parents[1]
def test_full_joint_delta_covariance_without_conditional_sigma():
    spec=R._Spec("RSM",2,4,"rasch")
    A=np.array([[1.,.1,.2,0,0],[.1,1.,0,.1,0],[.2,0,1.,.3,.2],[0,.1,.3,1.,.1],[0,0,.2,.1,1.]])
    V=A@A.T*.01
    f=dict(spec=spec,cov=V,names=["A","B"],model="RSM",delta=np.array([-.5,.5]),tau=np.array([-1.,.2,.8]),C=4,sd=1.2)
    t=R._tables(f)
    np.testing.assert_allclose(t["steps"]["SH(τ)"].iloc[-1]**2,V[2:4,2:4].sum(),atol=1e-14,rtol=0)
    np.testing.assert_allclose(t["latent"]["SH(σ)"].iloc[0]**2,1.2**2*V[-1,-1],atol=1e-14,rtol=0)
def test_failed_reference_cannot_be_reported_as_numeric_success():
    e=json.loads((ROOT/"validation/rsm_se/EXECUTION_FAILURE.json").read_text())
    assert e["status"]=="BLOCKED / NOT CERTIFIED"
    assert e["item_SE_attempts"]==1 and e["completed_item_SE_comparisons"]==0
    assert e["new_certificates"]==e["Monte_Carlo"]==0
    assert e["max_parameter_difference"] is None
    assert e["item_SE_discrepancy"] is None and e["person_SE_discrepancy"] is None
    assert e["internal_parameter_preservation"]=="NOT VERIFIED"
    assert e["production_code"]==e["historical_evidence"]=="UNCHANGED"
    assert "NOT COMPARABLE" in e["person_SE_definition"]["R_default"]

def test_recovered_joint_SE_and_matched_person_definition():
    import hashlib,io
    import pandas as pd
    here=ROOT/"validation/rsm_se";a=json.loads((here/"EVIDENCE.json").read_text());r=a["report"]
    assert r["status"]=="PASS / SCOPED NUMERICAL ONLY" and all(r["checks"].values())
    assert r["calibrations"]==r["Monte_Carlo"]==0
    assert r["R"]["mirt"]=="1.48" and r["R"]["native_class"]=="gpcmIRT"
    assert r["R"]["original_center_max_difference"]==r["R"]["restored_parameter_max_difference"]==0
    np.testing.assert_allclose(r["R"]["SE_state_drift"],r["R"]["SE_expected_state_drift"],atol=1e-10,rtol=0)
    assert r["protocol_sha256"]==hashlib.sha256((here/"PROTOCOL.md").read_bytes()).hexdigest()
    assert r["original_evidence_sha256"]==hashlib.sha256((ROOT/"validation/evidence/r_rsm.json").read_bytes()).hexdigest()
    for name,s in a["files"].items():assert hashlib.sha256(s.encode()).hexdigest()==a["sha256"][name]
    py=np.asarray(r["Python_SE"]);ref=np.asarray(r["R_SE"])
    assert np.all(abs(py-ref)<=1e-5+.001*abs(ref))
    assert r["standardized_covariance_max"]<=.005 and r["WLE_max_absolute"]<=.001
    assert r["normalized_score"]<=1e-6 and "NOT COMPARABLE" in r["default_WLE_SE"]
    C=pd.read_csv(io.StringIO(a["files"]["Python_covariance.csv"])).to_numpy()
    p=json.loads(a["files"]["point.json"]);k=r["J"];m=r["C"]-1
    idx=list(range(k+m-1))+[k+m];scales=np.r_[np.ones(k+m-1),p["sigma"]]
    V=C[np.ix_(idx,idx)]/np.outer(scales,scales)
    H=np.linalg.solve(V,np.eye(len(V)));eig=np.linalg.eigvalsh(H)
    assert eig[0]>1e-8*max(eig[-1],1)
    spec=R._Spec("RSM",k,r["C"],"rasch")
    point=np.r_[p["delta"],p["tau"][:-1],np.log(p["sigma"])]
    lo,hi=np.asarray(spec.bounds()).T
    assert np.all(point-lo>1e-6) and np.all(hi-point>1e-6)
