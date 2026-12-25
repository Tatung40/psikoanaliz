"""Full observed information and numerical-only scope. No confirmation draws."""
from pathlib import Path
import hashlib
import json
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import block_diag

from core import polytomous_information as info
from core import polytomous_observed_uncertainty as scope
from core.polytomous_link_newton import correct
from core.irt_polytomous_link_kernel import objective_gradient
from ui.poly_exports import localized

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"validation/poly_recovery"


def test_frozen_inputs_and_inventory():
    doc=json.loads((HERE/"manifest.json").read_text())
    assert len(doc["records"])==29
    for file,expected in doc["sha256"].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==expected,file


@pytest.mark.parametrize("model",["GRM","GPCM","PCM","NRM","RSM"])
@pytest.mark.parametrize("partial",[True,False])
def test_information_cross_blocks_and_missing_contributions(model,partial):
    x=np.array([[0,2],[1,0],[2,1],[1,1],[1,2],[0,1],[2,0]],float)
    if partial:
        x[-1,1]=np.nan
        x=np.vstack([x,[np.nan,np.nan]])
    v=np.array([[1.2,-.7,.4],[.92,-.5,.6]])
    if model=="NRM":
        v=np.array([[-1.4,.8,-.3,.1],[.81,.6,.5,-.2]])
    if model=="PCM":
        v=v[:,1:]
    if model=="RSM":
        v=np.c_[v[:,1:],[.15,.15]]
    z,w=np.polynomial.hermite.hermgauss(21)
    def obj(y):
        return info.Marginal(y,model,3,z*np.sqrt(2),w/np.sqrt(np.pi))
    f=obj(x)
    ll,g,I,_=f.evaluate(v)
    if partial:
        a,b,c,_=obj(x[:-1]).evaluate(v)
        np.testing.assert_allclose([ll],[a],atol=1e-12)
        np.testing.assert_allclose(b,g,atol=1e-12)
        np.testing.assert_allclose(c,I,atol=1e-12)
    assert np.max(abs(I[:v.shape[1],v.shape[1]:]))>1e-4
    if model!="RSM":
        _,D=info.slope_intercept(model,v)
    h=1e-5
    for k,e in enumerate(np.eye(v.size)):
        step=h*e.reshape(v.shape)
        a,b,*_=f.evaluate(v+step)
        c,d,*_=f.evaluate(v-step)
        assert abs((a-c)/(2*h)-g[k])<1e-8
        np.testing.assert_allclose((d-b)/(2*h),I[:,k],rtol=0,atol=1e-8)
        if model!="RSM":
            diff=info.slope_intercept(model,v+step)[0]-info.slope_intercept(model,v-step)[0]
            np.testing.assert_allclose(diff.ravel()/(2*h),D[:,k],atol=1e-9)


def test_extreme_grm_and_invalid_geometry():
    logs,S,H=info.terms("GRM",np.array([[4.9,-5.,-4.998]]),np.array([-14.,14.]))
    assert all(np.isfinite(a).all() for a in (logs,S,H))
    assert logs[0,1,1]<-90
    with pytest.raises(info.Refusal,match="ORDER"):
        info.terms("GRM",np.array([[1.,1.,1.]]),np.array([0.]))
    for matrix,code in [(np.diag([1.,0]),"INFORMATION"),(np.diag([1.,1e-10]),"CONDITION")]:
        with pytest.raises(info.Refusal,match=code):
            info.inverse(matrix)


@pytest.mark.parametrize("model",["GRM","GPCM"])
def test_registered_newton_preserves_full_link(model):
    p=json.loads((ROOT/f"validation/global_output_closure/MASTER_SECOND_{model}_LINK_EVIDENCE.json").read_text())
    X,Y=[p['forms'][side]['packet'] for side in ('X','Y')]
    V=block_diag(X['covariance'],Y['covariance'])
    center=np.r_[X['center'],Y['center']]
    ref=p["R_methods"]["SL"]
    t,w=np.polynomial.hermite.hermgauss(30)
    t*=np.sqrt(2)
    w/=np.sqrt(np.pi)
    start=np.array(ref["AB"])+[0,1e-7]
    q,g=objective_gradient(np.r_[start,center],model,"SL",t,w)
    previous=dict(AB=start,passed=False,gradient_max=max(abs(g)))
    assert previous["gradient_max"]>1e-8
    new=correct(previous,center,V,model,t,w)
    assert new['passed'] and new['gradient_max']<=1e-8
    assert objective_gradient(np.r_[new['AB'],center],model,"SL",t,w)[0]<=q
    assert correct(new,center,V,model,t,w) is new
    np.testing.assert_allclose(new['AB'],ref['AB'],atol=1e-5,rtol=0)
    scale=np.sqrt(np.diag(ref['covariance']))
    assert np.max(abs(np.array(new['covariance'])-ref['covariance'])/np.outer(scale,scale))<.001


def test_reference_mandatory_and_separate(tmp_path,monkeypatch):
    assert scope.supported("GPCM",True,True)
    assert not scope.supported("GPCM",False)
    assert scope.supported("GRM",False)
    p=tmp_path/"routes.json"
    p.write_bytes(scope.REFERENCE.read_bytes()+b" ")
    monkeypatch.setattr(scope,"REFERENCE",p)
    assert not scope.supported("GPCM",True,True)
    assert not scope.supported("GRM",False)


@pytest.mark.parametrize("language",["tr","en"])
def test_export_localization(language):
    from core.polytomous_inference import export_bundle
    a=pd.DataFrame({"Madde":["Q1"],"SH":[.014],"%95 GA alt":[np.nan]})
    _,archive=export_bundle(a)
    with zipfile.ZipFile(io.BytesIO(localized(archive,language,"scope"))) as z:
        b=z.read("Parametre_SH_GA.csv")
        assert b.startswith(b"\xef\xbb\xbf")
        tab=pd.read_csv(io.BytesIO(b))
        book=pd.read_excel(z.open("Parametre_SH_GA.xlsx"))
        assert tab.columns[1]==("SH" if language=="tr" else "SE")
        pd.testing.assert_frame_equal(tab,book)
        assert z.read("KAPSAM.txt")==b"scope"
