"""No fits: prospective arithmetic and immutable independent R evidence."""
import hashlib,json
from pathlib import Path
import numpy as np
from validation.mirt_numerical_closure.micro_fixed import patterns,derivative_audit,objective_derivatives
ROOT=Path(__file__).resolve().parents[1]

def test_new_patterns_and_full_joint_derivatives():
    x=patterns(10)
    assert x.shape==(32,10) and np.array_equal(x,patterns(10))
    assert all(set(x[:,i])==set(range(5)) for i in range(10))
    a=np.array([[1.,0.],[.4,1.2]])
    b=np.array([[-1.,-.3,.5,1.2],[-1.2,-.2,.4,1.]])
    S=np.array([[1.,.25],[.25,1.]])
    audit=derivative_audit(np.array([1,3]),a,b,S)
    assert all(v["score_error"]<=1e-5 and v["hessian_error"]<=1e-4 for v in audit)
    _,_,h=objective_derivatives([.23,-.41],[1,3],a,b,S)
    assert np.linalg.eigvalsh(h).min()>=np.linalg.eigvalsh(np.linalg.inv(S)).min()
    assert h[0,1]!=0

def test_archive_and_output_specific_scientific_gates():
    here=ROOT/"validation/mirt_numerical_closure"
    e=json.loads((here/"MICRO_EVIDENCE.json").read_text())
    r=e["report"]
    assert r["calibration_count"]==0 and r["execution"]=="COMPLETED / NO ITEM FITS"
    assert r["protocol_sha256"]==hashlib.sha256((here/"MICRO_PROTOCOL.md").read_bytes()).hexdigest()
    assert r["frozen_archive_sha256"]==hashlib.sha256((here/"EVIDENCE.json").read_bytes()).hexdigest()
    for name,text in e["files"].items():
        assert hashlib.sha256(text.encode()).hexdigest()==e["sha256"][name]
    criteria=json.loads((ROOT/"validation/mirt_stage1/criteria.json").read_text())
    assert set(r["reports"])=={"M255_fixed","EFA_fixed"}
    for case,report in r["reports"].items():
        assert report["calibration_count"]==0 and report["ID_order"]=="EXACT"
        assert report["N"]==32 and report["GH"]==15 and report["source_fit_converged"]
        assert report["R"]["version"]=="1.48"
        assert report["R"]["constraints_valid"]
        assert report["R"]["execution"]=="SAVED ESTIMATES / NO M-STEP"
        c=report["checks"]
        assert c["IIF"]["tolerance"]==criteria["mapping_information"]
        assert c["TIF"]["tolerance"]==report["J"]*criteria["mapping_information"]
        assert c["posterior_covariance"]["tolerance"]==1e-10
        assert c["MAP"]["tolerance"]==criteria["calibration_EAP"]
        for key,v in c.items():
            if v["status"]=="PASS":
                assert v["max_absolute"]<=v["tolerance"]
                if key=="MAP":
                    assert report["R"]["MAP_all_converged"]
                    assert all(p["max_projected_gradient"]<=1e-5 and p["min_hessian_eigenvalue"]>0 for p in report["physical_MAP"].values())
            else:
                assert key=="MAP" and "WITHHELD" in v["status"]
        assert all(z["score_error"]<=1e-5 and z["hessian_error"]<=1e-4 for z in report["derivative_audit"])

    # Never promote the near-identical but unsuccessful M255 MAP result.
    r0=r["reports"]["M255_fixed"]
    assert "WITHHELD" in r0["checks"]["MAP"]["status"]
    assert r0["physical_MAP"]["Python"]["max_projected_gradient"]>1e-5
    assert r0["R"]["MAP_all_converged"] is False
    assert r["reports"]["EFA_fixed"]["checks"]["MAP"]["status"]=="PASS"
