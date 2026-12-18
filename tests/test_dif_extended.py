"""No simulations. Structural checks use existing public fixtures."""
import io
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
from core.dif_extended import analyze,cmh
from ui.dif_extended_view import present, package


def fixture():
    f = pd.read_csv("tests/fixtures/irt_b10/data_dif2pl_mixed.csv")
    f["A"] = np.arange(len(f))%3
    f["B"] = np.arange(len(f))%2
    return f


def test_exact_cmh_and_invariance():
    # Fixed margins hypergeometric E=5, Var=25/19. No correction.
    y = np.array([1]*8+[0]*2+[1]*2+[0]*8)
    g = np.repeat([0,1],10)
    for a,b in [(y,g),(1-y,1-g)]:
        stat,df,k = cmh(a,b,np.zeros(20))
        assert (df,k)==(1,1)
        assert stat==pytest.approx(9*19/25)


def test_batch_intersection_and_exports():
    f = fixture()
    plan = dict(anchors=["M1","M2","M3"],targets=["M4","M5"],groups=["A","B"],methods=["CMH"])
    t = analyze(f,**plan)
    assert len(t)==4 and t.groups.tolist()==[3,3,2,2]
    assert (t.holm>=t.p).all() and t.holm.min()==pytest.approx(min(1,4*t.p.min()))
    joint = analyze(f,**plan,mode="intersection")
    assert joint.df.tolist()==[5,5] and (joint.groups==6).all()
    for lang in [0,1]:
        tab = present(t,lang)
        with zipfile.ZipFile(io.BytesIO(package(tab,plan,lang))) as z:
            assert json.loads(z.read("manifest.json"))==plan
            assert ("Experimental" if lang else "Deneysel") in z.read("DIF.txt").decode()
            np.testing.assert_allclose(pd.read_csv(z.open("DIF.csv")).holm,t.holm,atol=1e-15,rtol=0)


def test_refusals():
    f = fixture()
    with pytest.raises(ValueError,match="design"):
        analyze(f,["M1"],["M1"],["A"])
    with pytest.raises(ValueError,match="unadjusted"):
        analyze(f,["M1"],["M2"],["A"],adjust=["B"])
    f["alias"] = f.A
    with pytest.raises(ValueError,match="rank"):
        analyze(f,["M1"],["M2"],["A"],adjust=["alias"],methods=["LR"])
    f.loc[0,"M2"] = np.nan
    with pytest.raises(ValueError,match="missing"):
        analyze(f,["M1"],["M2"],["A"])

@pytest.mark.parametrize("path,expected",[
    ("tests/fixtures/irt_b10/data_dif2pl_mixed.csv",0.9224039622665455),
    ("validation/dif_classical_r/ordinal_dif078.csv",1.870613172231051),
])
def test_margin_count_elimination_reference(path,expected):
    x = pd.read_csv(path).iloc[:,1:5].to_numpy(int)
    g = np.arange(len(x))%3
    y = x[:,-1]
    for group,resp in [(g,y),(2-g,y.max()-y)]:
        stat,df,k = cmh(resp,group,x[:,:3].sum(1))
        assert abs(stat-expected)<=1e-10
        assert df==2*y.max() and k>0


def test_bilingual_preview_and_stale_data():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string("""
import streamlit as st
import pandas as pd
from ui.i18n import LANGUAGE_KEY
from ui.dif_extended_view import render
f=pd.read_csv('tests/fixtures/irt_b10/data_dif2pl_mixed.csv')
st.session_state[LANGUAGE_KEY]=st.session_state.get('loc','tr')
if st.session_state.get('change',False):
    f.loc[0,'M4']=1-f.loc[0,'M4']
render(f,list(f.columns[1:]),None)
""",default_timeout=30).run()
    for key,values in [('dx_groups',['Grup']),('dx_anchors',['M1','M2','M3']),
                       ('dx_targets',['M4']),('dx_methods',['CMH'])]:
        app.multiselect(key=key).set_value(values)
    app.run()
    app.button(key="dx_run").click().run()
    assert not app.exception and len(app.dataframe)==1
    assert "Madde" in app.dataframe[0].value and "p" not in app.dataframe[0].value
    first = app.session_state["dx_result"][0]
    app.session_state["loc"]="en"
    app.run()
    assert not app.exception and "Item" in app.dataframe[0].value
    assert first==app.session_state["dx_result"][0] and len(app.get("download_button"))==1
    app.session_state["change"]=True
    app.run()
    assert not app.exception and not app.dataframe and not app.get("download_button")


def test_translation_pairs():
    from ui.dif_extended_view import LABELS
    assert all(len(pair)==2 and all(s.strip() for s in pair) for pair in LABELS.values())


def test_ordinal_exact_derivatives_and_completion(monkeypatch):
    from types import SimpleNamespace
    from scipy.optimize import root as real_root
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    import core.dif_extended as ext
    counts = np.array([[19,23,17,11],[15,22,20,13],[12,19,22,17],
                       [11,22,18,19],[8,17,24,21],[6,13,24,27]])
    x = np.repeat(np.array([[i//2-1,i%2] for i in range(6)]),counts.sum(1),axis=0)
    y = np.concatenate([np.repeat(np.arange(4),v) for v in counts])
    model = OrderedModel(y,x,distr="logit")
    point = np.array([.3,-.2,-1.,.2,-.1])
    value,score,h = ext._ordinal_nll(y,x,point)
    step = 1e-4*np.eye(len(point))
    fd = np.array([(-model.loglike(point+e)+model.loglike(point-e))/2e-4 for e in step])
    fd_h = np.column_stack([(ext._ordinal_nll(y,x,point+e)[1]
                             -ext._ordinal_nll(y,x,point-e)[1])/2e-4 for e in step])
    assert abs(value+model.loglike(point))<1e-9
    assert np.max(abs(score-fd))/len(y)<1e-7
    assert np.max(abs(h-fd_h))/len(y)<1e-7
    baseline = model.fit(method="bfgs",gtol=1e-9,maxiter=500,disp=False)
    start = np.asarray(baseline.params)+1e-7
    # Force only the failure flag; completion must actually solve the score.
    monkeypatch.setattr(OrderedModel,"fit",lambda self,**kw:
                        SimpleNamespace(params=start,mle_retvals={"converged":False}))
    assert ext.regression(y,x)==pytest.approx(baseline.llf,abs=1e-8)
    def failed_root(*args,**kwargs):
        result = real_root(*args,**kwargs)
        result.success = False
        return result
    monkeypatch.setattr(ext,"root",failed_root)
    with pytest.raises(ValueError,match="convergence"):
        ext.regression(y,x)


def test_mg_rasch_failed_optimizer_completion(monkeypatch):
    import itertools
    from scipy.optimize import OptimizeResult, minimize as real_minimize
    import core.dif_extended as ext
    data,groups = [],[]
    for group in (0,1):
        for bits in itertools.product((0,1),repeat=4):
            count = 4+sum(bits)+group*(2*bits[0]+bits[-1])
            data.extend([bits]*count)
            groups.extend([[group]]*count)
    y,z = np.array(data),np.array(groups,float)
    baseline = ext.latent(y,z,0)
    # Structural regression: real BFGS parameters followed by deliberately
    # failed optimizer flags; genuine root convergence is still mandatory.
    def failed_minimize(fun,x0,**kw):
        if kw["method"]=="trust-exact":
            return OptimizeResult(x=x0,success=False)
        result = real_minimize(fun,x0,**kw)
        result.x = result.x+1e-7
        result.success = False
        return result
    monkeypatch.setattr(ext,"minimize",failed_minimize)
    assert ext.latent(y,z,0)==pytest.approx(baseline,abs=1e-8)
