"""No-fit prospective CFA campaign contracts."""
import json,hashlib
import numpy as np
import pandas as pd
import pytest
from validation.mirt_cfa_phase1 import runner as C
@pytest.fixture(scope="module")
def data(tmp_path_factory):return C.prepare(tmp_path_factory.mktemp("cfa"))
def test_fixtures_categories_anchors_shared_data_and_no_missing(data):
    hashes={}
    for model in C.MODELS:
        folder=data/model;cfg=C.read(folder);x=pd.read_csv(folder/"data.csv")
        assert x.shape==(500,10 if model=="NRM" else 15) and not x.isna().any().any()
        assert all(set(x[k])==set(range(cfg["n_categories"])) for k in x)
        pat=np.asarray(cfg["pattern"]);assert (pat.sum(1)==1).all() and (pat.sum(0)>=5).all()
        assert cfg["priors"] is None and cfg["correlated"] and cfg["n_quadpts"]==15
        hashes[model]=C.digest(folder/"data.csv")
    assert hashes["Rasch"]==hashes["2PL"]
    assert hashes["GRM"]==hashes["PCM"]==hashes["GPCM"]
    assert len(set(hashes.values()))==3
@pytest.mark.parametrize("model",C.MODELS)
def test_fixed_public_scoring_without_em(model,data,monkeypatch):
    import mirt
    def forbidden(*a,**k):raise AssertionError("No calibration in fixed contract")
    monkeypatch.setattr(mirt.EMEstimator,"fit",forbidden)
    cfg=C.read(data/model);engine=C.initial(model,cfg["k"],cfg["n_categories"])
    f=C.fixed_result(engine,[[1.,.25],[.25,1.]],500)
    assert f.n_iterations==0 and not f.converged and f.model.is_fitted
    x=pd.read_csv(data/model/"data.csv").to_numpy()[:3]
    score=mirt.fscores(f,x,method="EAP",n_quadpts=15)
    assert np.asarray(score.theta).shape==(3,2) and np.isfinite(score.standard_error).all()
def test_dynamic_r_reference_and_frozen_thresholds():
    source=(C.HERE/"reference.R").read_text()
    assert "length(ds)==C-1" in source and "length(ds)==C" in source
    assert "for(n in seq_len(nrow(dat)))" in source and "seq_len(16)" not in source
    assert "rep(TRUE,C-1)" in source and "posterior_covariance.csv" in source
    assert "A<-rbind(A" in source and "same_attributes(sv,native_attributes)" in source
    assert "L-BFGS-B" in source and "lower=rep(-6,Q)" in source
    assert C.digest(C.ROOT/"validation/mirt_stage1/criteria.json")=="5b666c899ee9cc53e3683b99fe6d192816fdcc0731ca0a32b61607f612910d44"
def test_unregistered_outputs_are_not_certified_and_failures_preserved(tmp_path):
    assert C.discrepancy([1.],[1.2])["status"]=="MEASURED / NOT CERTIFIED"
    assert C.discrepancy([1.],[1.2],.001)["status"]=="FAIL"
    proof=dict(report=dict(protocol_sha256=C.digest(C.HERE/"PROTOCOL.md"),criteria_sha256=C.digest(C.ROOT/"validation/mirt_stage1/criteria.json"),fixed=dict.fromkeys(C.MODELS),status="FAIL",models={}),
        files={"original.txt":"original"},sha256={"original.txt":hashlib.sha256(b"original").hexdigest()})
    path=tmp_path/"evidence.json";C.dump(path,proof)
    assert C.audit(path)["scientific_status"]=="FAIL"
    proof["files"]["original.txt"]="changed";C.dump(path,proof)
    with pytest.raises(AssertionError):C.audit(path)

def test_r_seed_mapping_preserves_original_fixture_seeds():
    source=(C.HERE/"reference.R").read_text()
    assert "set.seed(as.integer(cfg$seed %% .Machine$integer.max))" in source
    assert all(0<int(v%2147483647)<2147483647 for v in C.SEEDS.values())

@pytest.mark.parametrize("model",["Rasch","2PL","NRM"])
def test_saved_r_intercepts_public_loader_shape_and_scoring(model,monkeypatch):
    import mirt
    from mirt.results import FitResult
    monkeypatch.setattr(mirt.EMEstimator,"fit",lambda *a,**k:pytest.fail("Cross-scoring must not refit"))
    Cn=4 if model=="NRM" else 2
    f=C.fixed_result(C.initial(model,10,Cn),[[1.,.25],[.25,1.]],3)
    p=f.model.parameters
    slopes=p["slopes"]
    raw=p["intercepts"] if model=="NRM" else p["intercepts"][:,None]
    values=C.reference_parameter_payload(model,slopes,raw)
    assert np.asarray(values["intercepts"]).shape==((10,4) if model=="NRM" else (10,))
    payload=f.to_dict(include_standard_errors=False);payload["parameters"]=values
    restored=FitResult.from_dict(payload)
    np.testing.assert_array_equal(restored.model.parameters["intercepts"],p["intercepts"])
    responses=np.zeros((3,10),dtype=int)
    np.testing.assert_allclose(mirt.fscores(restored,responses,n_quadpts=15).theta,mirt.fscores(f,responses,n_quadpts=15).theta,atol=0,rtol=0)
    if model!="NRM":
        with pytest.raises(ValueError):C.reference_parameter_payload(model,slopes,np.zeros((10,2)))
