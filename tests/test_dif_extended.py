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
