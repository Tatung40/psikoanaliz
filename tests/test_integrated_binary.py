"""Numerical, binding and refusal checks. No replication campaign."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import irt_observed_binary as numeric
from core import irt_masked_univariate as masked
from core import equating_link_uncertainty as links
from core.irt_modal_completion import unique_mode

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("case,est",[("1PL_fixed","MAP"),*sorted(numeric.MASKED),("3PL","ML")])
def test_full_louis_and_prior_in_physical_chart(case,est):
    x=np.array([[1.,0,0],[0,1,np.nan],[1,1,0],[np.nan,np.nan,np.nan],[1,0,0]])
    e=numeric.Engine(x,case,est)
    v=np.array([1.3,-.5,.16,.92])[e.kind]
    ll,obj,g,I=e(v,True)
    assert np.isfinite([ll,obj]).all()
    assert (obj!=ll)==(est=="MAP")
    for i,u in enumerate(np.eye(len(v))*1e-5):
        plus,minus=e(v+u),e(v-u)
        a,b=e(v+u/2),e(v-u/2)
        def richardson(k):
            return (4*(a[k]-b[k])/1e-5-(plus[k]-minus[k])/2e-5)/3
        assert g[i]==pytest.approx(richardson(1),abs=2e-8)
        np.testing.assert_allclose(I[i],-richardson(2),atol=2e-6,rtol=1e-7)
    assert np.count_nonzero(np.triu(I,1))


def test_registered_route_never_falls_through(monkeypatch):
    def missing(*a,**k):
        raise ValueError("missing proof")
    monkeypatch.setattr(masked,"_profile",missing)
    for model,shape in numeric.REGISTERED.items():
        with pytest.raises(ValueError,match="missing proof"):
            masked.resolve(model,False,"MAP",shape,numeric.SETTINGS)
    with pytest.raises(ValueError,match="missing proof"):
        masked.resolve("GPCM",False,"ML",(500,8),masked.SETTINGS,4)
    with pytest.raises(ValueError):
        masked.resolve("4PL",False,"ML",(40,8),numeric.SETTINGS)
    for model,est in (("3PL","ML"),("1PL","MAP"),("2PL","MAP")):       # opened by tests/test_irt_recovery.py evidence
        assert masked.resolve(model,False,est,(40,8),numeric.SETTINGS)["solver"]==numeric.VERSION


@pytest.mark.parametrize("x", [[[np.nan]],[[np.inf,1]],[[1,2]],[[0,np.nan],[1,np.nan]]])
def test_invalid_masks(x):
    with pytest.raises(ValueError):
        numeric.Engine(x,"2PL","ML")


def test_no_active_or_singular_fallback():
    e=numeric.Engine([[1,0,1],[0,1,0]],"3PL","ML")
    v=np.array([1.,0.,0.])[e.kind]
    with pytest.raises(ValueError):
        numeric.audit(e,v)
    with pytest.raises(ValueError):
        numeric.audit(numeric.Engine([[1],[0]],"2PL","ML"),np.array([1.,0.]))


def test_archived_map_center_against_original_covariance():
    from validation.integrated_irt.archive import archived
    from core.irt_map3_precision_check import registered
    x,_,r,fit=archived()
    actual=registered(x.to_numpy(),np.asarray(r["center"]))
    s=np.array(r["SE"])
    assert np.max(abs(actual["covariance"]-r["covariance"])/np.outer(s,s))<=1e-5
    assert abs(fit["log_posterior"]-actual["common_objective"])<=1e-6
    assert actual["information_stability"]<=.001


def test_mode_veto():
    p=np.array([[1.,1.],[0.,0.],[0.,0.],[1.,1.]])
    assert unique_mode(p,np.array([1,0]),0,0)
    assert not unique_mode(p,np.array([1,1]),0,0)
    assert not unique_mode(p,np.array([1,0]),6,0)
    p[1]=[3,-3]
    p[2]=.25
    p[3]=.75
    assert not unique_mode(p,np.array([1,0]),0,0)


def test_mask_identity_no_mutable_or_borrowed_covariance():
    from validation.integrated_irt.check import sim
    x=sim(600,7,1,"r",20261226)
    names=list("ABCDEFG")
    out=masked.fit_partial(x,model="1PL",common_discrimination=True,items=names,**numeric.SETTINGS)
    assert out.fit.vcov is None and out.fit.refit_recipe is None and out.solver_settings!=masked.SETTINGS
    frames=masked.curvature(out,x,names)["tables"]
    assert set(frames)=={"Madde_Egrilik_SS","Ortak_Kovaryans"}
    assert frames["Ortak_Kovaryans"].shape==(8,9)
    assert not links.eligible_packet(out)
    with pytest.raises(ValueError):
        masked.curvature(out,x,names[::-1])
    with pytest.raises(ValueError):
        masked.observed_EAP(out,x[::-1])
    out.fit.log_likelihood-=1
    with pytest.raises(ValueError):
        masked.curvature(out,x,names)


def test_explicit_independence_only_matching_precision_packets():
    x=pd.read_csv(ROOT/"tests/fixtures/irt_b10/data_irt2pl_ok.csv").iloc[:,:9]
    def packet(frame):
        names=list(frame)
        out=numeric.fit_numeric(frame,"2PL","ML",names)
        assert not links.eligible_packet(out)
        return links.sampling_packet(out,frame,names)
    a,b=packet(x.iloc[:700]),packet(x.iloc[700:])
    with pytest.raises(ValueError):
        links.link(a,b,"haebara")
    for method,expected in (("haebara",.882803635616263),("stocking-lord",.893669377273227)):
        result=links.link(a,b,method,independent_forms_declared=True)
        assert abs(result["meta"]["A"]-expected)<=1e-7
        assert len(result["tables"])==3
    for bad in (a,dict(b,center=a["center"]),dict(b,settings=masked.SETTINGS)):
        with pytest.raises(ValueError):
            links.link(a,bad,"haebara",independent_forms_declared=True)
