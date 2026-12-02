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
