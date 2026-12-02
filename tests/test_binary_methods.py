"""Focused no-fit method contracts; actual R execution has its own archive."""
from types import SimpleNamespace
import numpy as np
import pytest
from core.irt_binary_methods import person_scores,modal_diagnostics
from validation.binary_methods.compare import native
import pandas as pd

def outcome(model="2PL"):
    p=pd.DataFrame(dict(a=np.ones(6),b=np.linspace(-1,1,6),c=np.zeros(6),d=np.ones(6)))
    obj=native(model,p)
    from mirt.results.fit_result import FitResult
    result=FitResult(model=obj,log_likelihood=0.,n_iterations=0,converged=True,standard_errors={},aic=0.,bic=0.,latent_mean=np.array([0.]),latent_covariance=np.eye(1))
    return SimpleNamespace(model=model,n_items=6,fit=result)

@pytest.mark.parametrize("method",["MAP","MLE","WLE","EAPsum"])
def test_actual_native_scores_no_refit_and_ids(method,monkeypatch):
    import mirt
    def forbidden(*a,**kw):raise AssertionError("No item recalibration allowed")
    monkeypatch.setattr(mirt,"fit_mirt",forbidden)
    fit=outcome();before=fit.fit.model.parameters
    x=np.array([[0,1,0,1,0,1],[1,0,1,0,1,0],[0,0,0,1,1,1]])
    out=person_scores(fit,x,method=method,identifiers=["z","a","q"])
    assert out.Birey.tolist()==["z","a","q"]
    assert out["Yetenek (θ)"].notna().all()
    for key,value in before.items():np.testing.assert_array_equal(fit.fit.model.parameters[key],value)

@pytest.mark.parametrize("method",["MAP","MLE","WLE"])
def test_missing_rows_masks_and_extreme_refusal(method):
    x=np.array([[0,1,np.nan,1,0,1],[np.nan]*6,[0]*6,[1]*6])
    out=person_scores(outcome(),x,method=method,identifiers=[4,3,2,1])
    assert out.Birey.tolist()==[4,3,2,1]
    assert out["Gözlenen madde"].tolist()==[5,0,6,6]
    assert np.isnan(out.loc[1,"Yetenek (θ)"]) and np.isnan(out.loc[1,"SH (θ)"])
    if method=="MLE":assert out.loc[[2,3],"Yetenek (θ)"].isna().all()

def test_eapsum_missing_is_explicitly_unsupported():
    with pytest.raises(ValueError,match="EAPsum"):
        person_scores(outcome(),[[0,1,np.nan,0,1,1]],method="EAPsum")

def test_eap_delegates_without_changing_existing_output(monkeypatch):
    import core.irt_binary_persons as old
    token=object();calls=[]
    def existing(*args):calls.append(args);return token
    monkeypatch.setattr(old,"binary_person_abilities",existing)
    fit=outcome();data=np.array([[0,1,0,1,0,1]])
    assert person_scores(fit,data,identifiers=["x"])is token
    assert calls[0][0]is fit and calls[0][1]is data

def test_invalid_and_nonconverged_fail_closed():
    with pytest.raises(ValueError):person_scores(outcome(),[[0,1,2,0,1,1]],method="MAP")
    bad=outcome();bad.fit.converged=False
    with pytest.raises(ValueError,match="Yakınsamayan"):person_scores(bad,[[0,1,0,1,0,1]],method="MAP")
    with pytest.raises(ValueError,match="kimlik"):person_scores(outcome(),[[0,1,0,1,0,1]]*2,method="MAP",identifiers=["a","a"])

def test_native_fixed_a_initializer_preserves_unit_slope():
    fit=outcome("1PL")
    np.testing.assert_array_equal(fit.fit.model.parameters["discrimination"],np.ones(6))

@pytest.mark.parametrize("model,common,prior_key",[("1PL",False,"difficulty"),("1PL",True,"discrimination"),("2PL",False,"discrimination")])
def test_new_item_map_profiles_call_native_once_with_exact_prior(model,common,prior_key,monkeypatch):
    import mirt
    from core.irt_binary_item_map import fit_binary_item_map
    calls=[]
    sentinel=object()
    def fit(x,**kw):calls.append((x,kw));return sentinel
    monkeypatch.setattr(mirt,"fit_mirt",fit)
    x=np.tile([[0,1,0,1],[1,0,1,0]],(5,1))
    out=fit_binary_item_map(x,model=model,common_discrimination=common)
    assert len(calls)==1 and out.fit is sentinel and out.estimation=="MAP"
    kw=calls[0][1]
    assert set(kw["priors"])=={prior_key}
    assert kw["priors"][prior_key].mu==0
    assert kw["priors"][prior_key].sigma==(2 if prior_key=="difficulty"else .5)
    assert kw["n_quadpts"]==21 and kw["tol"]==1e-4 and kw["max_iter"]==500
    if common:assert kw["constraints"]==[{"parameter":"discrimination","items":[0,1,2,3]}]
    else:assert "constraints" not in kw

def test_item_map_rejects_other_models_and_invalid_data(monkeypatch):
    import mirt
    from core.irt_binary_item_map import fit_binary_item_map
    monkeypatch.setattr(mirt,"fit_mirt",lambda *a,**kw:pytest.fail("Must reject before native fit"))
    for model in ("3PL","4PL","GRM"):
        with pytest.raises(ValueError):fit_binary_item_map(np.ones((4,4)),model=model)
    with pytest.raises(ValueError):fit_binary_item_map([[0,1,np.nan]]*4,model="2PL")

def test_eapsum_is_score_based_not_pattern_eap():
    import mirt
    fit=outcome()
    fit.fit.model.set_parameters(discrimination=np.linspace(.7,1.7,6))
    x=np.array([[1,1,0,0,0,0],[0,0,0,0,1,1]])
    summed=person_scores(fit,x,method="EAPsum")
    assert summed["Yetenek (θ)"].iloc[0]==summed["Yetenek (θ)"].iloc[1]
    pattern=mirt.fscores(fit.fit,x,method="EAP",n_quadpts=241).theta.ravel()
    assert abs(pattern[0]-pattern[1])>.01

def test_common_a_prior_product_identity():
    from scipy.stats import lognorm
    a=np.array([.1,.2,.5,1.,2.,5.])
    J=10;mu=-.25*(J-1)/J;sd=.5/np.sqrt(J)
    constant=J*lognorm.logpdf(1,.5)-lognorm.logpdf(1,sd,scale=np.exp(mu))
    np.testing.assert_allclose(J*lognorm.logpdf(a,.5),lognorm.logpdf(a,sd,scale=np.exp(mu))+constant,atol=1e-12,rtol=0)

def test_archived_independent_reference_gates_and_source_integrity():
    import hashlib,json
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    evidence=json.loads((root/"validation/binary_methods/EVIDENCE.json").read_text())
    assert evidence["inferential_certifications_added"]==0
    assert evidence["monte_carlo"]==0 and evidence["integration_status_at_archive"]=="PENDING_CLAUDE_UI"
    for path,sha in evidence["source_blobs"].items():
        raw=(root/path).read_bytes()
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==sha,path
    score=evidence["person_report"]
    for model,record in score["models"].items():
        assert record["mapping_probability_max"]<=1e-10
        for method,item in record["methods"].items():
            assert item["status"]=="MEASURED / GATES PASS",(model,method,item)
            assert item["theta_pass"] and item["uncertainty_pass"]
            if method in ("MAP","ML","WLE"):
                assert max(item["KKT"].values())<=1e-5
                assert item["objective_max"]<=1e-6
    for case,record in evidence["item_map_report"]["cases"].items():
        assert record["Python"]["converged"] and record["R"]["converged"]
        assert all(record["gates"].values()),(case,record["gates"])
        fixture="data_irt2pl_ok.csv" if case=="2PL" else "data_irt1pl_ok.csv"
        assert record["actual_R_postfit"]["persons"]==len(pd.read_csv(root/"tests/fixtures/irt_b10"/fixture))
    assert evidence["failed_common_prior_report"]["cases"]["1PL_common"]["status"]=="FAIL"

def test_archive_masks_alignment_and_no_silent_interval_claims():
    import io,json
    from pathlib import Path
    evidence=json.loads((Path(__file__).resolve().parents[1]/"validation/binary_methods/EVIDENCE.json").read_text())
    files=evidence["person_files"]
    for model in ("1PL","2PL","3PL","4PL"):
        x=pd.read_csv(io.StringIO(files[model+"/responses.csv"])).to_numpy(float)
        assert len(x)==39 and np.isnan(x[-1]).all()
        assert all(np.isnan(x[row]).any() and np.isfinite(x[row]).any() for row in range(34,38))
        for method in ("EAP","MAP","ML","WLE","EAPsum"):
            py=pd.read_csv(io.StringIO(files[model+"/Python_"+method+".csv"]))
            r=pd.read_csv(io.StringIO(files[model+"/R_"+method+".csv"]))
            np.testing.assert_array_equal(py.row,r.row)
            refused=evidence["person_report"]["models"][model]["methods"][method]["refused_rows"]
            use=~py.row.isin(refused)
            assert np.all(np.isfinite(py.theta[use])) and np.all(np.isfinite(r.theta[use]))
            assert np.max(abs(py.theta[use]-r.theta[use]))<=1e-3
            diff=abs(py.uncertainty[use]-r.uncertainty[use])
            assert np.all(diff<=1e-5+1e-3*abs(r.uncertainty[use]))
            assert 39 not in py.row.tolist()
            if method=="EAPsum":assert py.row.max()==34

@pytest.mark.parametrize("method",["MAP","MLE","WLE","EAPsum"])
def test_actual_person_csv_xlsx_roundtrip(method):
    import io
    x=np.array([[0,1,0,1,0,1],[1,0,1,0,1,0],[np.nan]*6])
    if method=="EAPsum":x=x[:2]
    ids=["b-3","b-1","b-2"][:len(x)]
    frame=person_scores(outcome(),x,method=method,identifiers=ids)
    csv=pd.read_csv(io.StringIO(frame.to_csv(index=False)))
    buf=io.BytesIO();frame.to_excel(buf,index=False,engine="openpyxl");buf.seek(0)
    excel=pd.read_excel(buf,engine="openpyxl")
    for restored in (csv,excel):
        assert restored.Birey.tolist()==ids
        assert restored["Yöntem"].tolist()==[method]*len(x)
        assert restored["Belirsizlik türü"].tolist()==frame["Belirsizlik türü"].tolist()
        assert restored["Durum"].tolist()==frame["Durum"].tolist()
        for column in ("Yetenek (θ)","SH (θ)"):
            np.testing.assert_allclose(restored[column],frame[column],rtol=0,atol=1e-12,equal_nan=True)
