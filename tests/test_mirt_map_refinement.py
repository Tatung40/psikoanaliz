"""Focused native MAP refinement checks; no item calibration."""
import io,json
from pathlib import Path
import numpy as np,pandas as pd,pytest,mirt
from core.irt_mirt_scoring import scoring_fit
from core import irt_mirt_scoring_refinement as M
from tests.test_mirt_logspace_production import example

def test_actual_logspace_gradient_hessian_and_missing_objective():
    o=example();f=scoring_fit(o["fit"]);f.latent_mean=np.array([.2,-.3])
    precision=np.linalg.inv(f.latent_covariance)
    x=np.array([3,-1]);t=np.array([.23,-.41])
    value,g,h=M.posterior_qgh(f.model,x,t,f.latent_mean,precision)
    expected=-f.model.log_likelihood(x[None],t[None])[0]+.5*(t-f.latent_mean)@precision@(t-f.latent_mean)
    np.testing.assert_allclose(value,expected,atol=1e-12,rtol=0)
    for step in (1e-4,5e-5):
        eye=np.eye(2)*step
        gn=np.array([(M.posterior_qgh(f.model,x,t+d,f.latent_mean,precision)[0]-M.posterior_qgh(f.model,x,t-d,f.latent_mean,precision)[0])/(2*step) for d in eye])
        hn=np.column_stack([(M.posterior_qgh(f.model,x,t+d,f.latent_mean,precision)[1]-M.posterior_qgh(f.model,x,t-d,f.latent_mean,precision)[1])/(2*step) for d in eye])
        np.testing.assert_allclose(g,gn,atol=1e-5,rtol=0)
        np.testing.assert_allclose(h,hn,atol=1e-4,rtol=0)
    assert h[0,1]!=0 and np.linalg.eigvalsh(h).min()>0

def test_bounded_refinement_keeps_result_api_raw_values_and_ids(monkeypatch):
    o=example();f=scoring_fit(o["fit"]);x=o["coded"].to_numpy();ids=list(o["coded"].index)
    raw=mirt.fscores(f,x,method="MAP",person_ids=ids)
    raw.theta=raw.theta+np.array([1e-4,-2e-4])
    oldtheta=raw.theta.copy();oldse=raw.standard_error.copy()
    refined,diag=M.refine_map_scores(f,x,raw)
    assert type(refined) is type(raw) and refined.person_ids==ids and refined.method=="MAP"
    assert diag.Refinement_success.all() and diag.Refined_projected_gradient.max()<=1e-5
    assert (diag.Refinement_steps>0).all()
    assert np.all(refined.theta>=-6) and np.all(refined.theta<=6)
    np.testing.assert_array_equal(raw.theta,oldtheta)
    np.testing.assert_array_equal(raw.standard_error,oldse)
    np.testing.assert_array_equal(diag[["Raw_F1","Raw_F2"]],oldtheta)
    assert np.all(diag.Refined_negative_log_posterior<=diag.Raw_negative_log_posterior+1e-12)
    monkeypatch.setattr(M,"MAX_NEWTON_STEPS",0)
    refused,failed=M.refine_map_scores(f,x,raw)
    assert np.isnan(refused.theta).all() and (failed.Status=="WITHHELD").all()
    assert not failed.Refinement_success.any()

def test_actual_report_missing_rows_exports_and_cache_contract(monkeypatch):
    from core.irt_multidim import report
    from core.irt_mirt_missing import prepare
    from core.academic_screen_results import primary
    from core import irt_mirt_policy as P,reproducible as R
    o=example();d=pd.DataFrame((np.arange(36)[:,None]+np.arange(2)[None,:])%4,columns=["A","B"],dtype=float)
    d.iloc[0,:]=np.nan;d.iloc[1,0]=np.nan
    coded,labels,missing=prepare(d,"GPCM")
    o.update(coded=coded,missing=missing,labels=labels)
    ids=["P"+str(i) for i in range(len(d))]
    def forbidden(*a,**k):raise AssertionError("MAP report must not calibrate")
    monkeypatch.setattr(mirt,"fit_mirt",forbidden)
    result=report(o,person_ids=ids);table=result["tables"]["MAP"];diag=result["tables"]["MAPDiagnostics"]
    assert table.ID.tolist()==diag.ID.tolist()==ids
    assert table.loc[0,["F1","F2"]].isna().all()
    assert diag.loc[0,["Raw_F1","Raw_F2","Refined_F1","Refined_F2"]].isna().all()
    assert diag.loc[0,"Prior_only"] and diag.loc[1,"Prior_only"]==False
    assert not primary(dict(module="core.irt_mirt_scoring_refinement",function="refine_map_scores"))
    files=R.runtime_hashes([dict(module="core.irt_multidim",function="report")])
    assert "core/irt_mirt_scoring_refinement.py" in files
    for frame in (table,diag):
        csv=pd.read_csv(io.StringIO(frame.to_csv(index=False)))
        buf=io.BytesIO();frame.to_excel(buf,index=False)
        xls=pd.read_excel(io.BytesIO(buf.getvalue()))
        for restored in (csv,xls):
            assert restored.ID.tolist()==ids
            np.testing.assert_allclose(restored.select_dtypes("number"),frame.select_dtypes("number"),atol=1e-12,rtol=0,equal_nan=True)
    target=P.ROOT/"core/irt_mirt_scoring_refinement.py";read_bytes=Path.read_bytes;old=P.evidence_fingerprint()
    def changed(p):
        b=read_bytes(p)
        return b+b"\n# changed refinement" if p==target else b
    monkeypatch.setattr(Path,"read_bytes",changed)
    assert P.evidence_fingerprint()!=old

def test_active_theta_bound_and_prior_only_preserve_kkt_meaning():
    o=example();f=scoring_fit(o["fit"])
    f.latent_mean=np.array([9.,9.])
    raw=mirt.fscores(f,[[-1,-1]],method="MAP",person_ids=["EMPTY"])
    refined,diag=M.refine_map_scores(f,[[-1,-1]],raw)
    assert diag.Prior_only.all() and diag.At_theta_bound.all()
    assert diag.Refinement_success.all()
    np.testing.assert_allclose(refined.theta,[[6,6]],atol=1e-8,rtol=0)
    assert diag[["Raw_F1","Raw_F2","Refined_F1","Refined_F2"]].isna().all().all()

def test_nan_and_negative_missing_are_equivalent_and_infinity_rejected():
    o=example();f=scoring_fit(o["fit"]);x=o["coded"].to_numpy(dtype=float,copy=True)
    x[0,0]=np.nan;x[1,:]=np.nan
    raw=mirt.fscores(f,x,method="MAP",person_ids=list(o["coded"].index))
    nan_result,nd=M.refine_map_scores(f,x,raw)
    negative=np.where(np.isnan(x),-1,x)
    neg_result,dd=M.refine_map_scores(f,negative,raw)
    np.testing.assert_allclose(nan_result.theta,neg_result.theta,atol=0,rtol=0,equal_nan=True)
    assert nd.Prior_only.tolist()==dd.Prior_only.tolist()==[False,True,False,False]
    invalid=x.copy();invalid[0,1]=np.inf
    with pytest.raises(ValueError):
        M.refine_map_scores(f,invalid,raw)

def test_frozen_actual_production_and_independent_r_map_evidence():
    import hashlib
    root=Path(__file__).resolve().parents[1];here=root/"validation/mirt_numerical_closure"
    archive=json.loads((here/"MAP_KKT_EVIDENCE.json").read_text());r=archive["report"]
    assert r["status"]=="PASS / SCOPED CONDITIONAL MAP NUMERICAL"
    assert r["item_calibrations"]==r["Monte_Carlo"]==0
    assert r["N"]==32 and r["R_all_converged"]
    assert r["raw_python_max_gradient"]>1e-5
    assert r["Python_max_projected_gradient"]<=1e-5 and r["R_max_projected_gradient"]<=1e-5
    assert r["coordinate"]["tolerance"]==.001 and r["coordinate"]["max_absolute"]<=.001
    assert r["objective"]["tolerance"]==1e-8 and r["objective"]["max_absolute"]<=1e-8
    assert r["protocol_sha256"]==hashlib.sha256((here/"MAP_KKT_PROTOCOL.md").read_bytes()).hexdigest()
    assert r["original_negative_evidence_sha256"]==hashlib.sha256((here/"MICRO_EVIDENCE.json").read_bytes()).hexdigest()
    for name,value in r["source_sha256"].items():
        assert value==hashlib.sha256((root/name).read_bytes()).hexdigest()
    for name,text in archive["files"].items():
        assert hashlib.sha256(text.encode()).hexdigest()==archive["sha256"][name]
    p=pd.read_csv(io.StringIO(archive["files"]["production_MAP.csv"]))
    rd=pd.read_csv(io.StringIO(archive["files"]["analytic_MAP/map.csv"]))
    dg=pd.read_csv(io.StringIO(archive["files"]["production_MAP_diagnostics.csv"]))
    assert p.ID.tolist()==rd.ID.tolist()==dg.ID.tolist()
    assert (rd.Convergence==0).all() and dg.Refinement_success.all()
    np.testing.assert_allclose(p[["F1","F2"]],rd[["F1","F2"]],atol=.001,rtol=0)
    assert (dg.Refinement_steps>0).sum()==7 and dg.Refinement_steps.max()==1
    traces=json.loads(archive["files"]["native_optimizer_trace.json"])
    data=pd.read_csv(io.StringIO(archive["files"]["data.csv"])).to_numpy()
    worst=next(t for t in traces if np.array_equal(t["pattern"][0],data[3]))
    assert worst["status"]==0 and "RELATIVE REDUCTION" in worst["message"]
    old=json.loads((here/"MICRO_EVIDENCE.json").read_text())["report"]["reports"]
    assert "WITHHELD" in old["M255_fixed"]["checks"]["MAP"]["status"]
    for case in old.values():
        assert case["checks"]["TIF"]["status"]==case["checks"]["posterior_covariance"]["status"]=="PASS"
    assert old["EFA_fixed"]["checks"]["MAP"]["status"]=="PASS"
