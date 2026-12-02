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
