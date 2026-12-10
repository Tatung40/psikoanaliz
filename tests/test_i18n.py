import json
from pathlib import Path
from string import Formatter
import numpy as np
import pandas as pd
import pytest
from ui.i18n import CATALOG,LANGUAGE_KEY,language,t,label,localized_frame

def test_catalog_complete_pairs_and_placeholders():
    for key,row in CATALOG.items():
        assert set(row)=={"tr","en"} and all(isinstance(v,str) and v for v in row.values())
        fields=lambda v:{f for _,f,_,_ in Formatter().parse(v) if f}
        assert fields(row["tr"])==fields(row["en"])
    assert language({})=="tr" and language({LANGUAGE_KEY:"en"})=="en"
    with pytest.raises(KeyError): t("not.registered")
    with pytest.raises(ValueError): t("nav.home","de")

def test_presentation_never_translates_user_data_or_changes_numeric_values():
    frame=pd.DataFrame({"Parametre":["Ana Sayfa","Kullanım Kılavuzu"],"Kestirim":[np.pi,np.nan]})
    out=localized_frame(frame,{"Kestirim":"result.estimate"},"en")
    assert list(out.columns)==["Parametre","Estimate"]
    pd.testing.assert_series_equal(out["Parametre"],frame["Parametre"])
    np.testing.assert_array_equal(out["Estimate"].to_numpy(),frame["Kestirim"].to_numpy())
    assert list(frame.columns)==["Parametre","Kestirim"]
    assert label("Ana Sayfa","en")=="Home"

def test_language_selector_rerun_does_not_refit_or_reset_canonical_selection():
    from streamlit.testing.v1 import AppTest
    script="""
import streamlit as st
from ui.i18n import render_language_selector
render_language_selector(st)
choice=st.selectbox("Canonical model",["Rasch","2PL"],key="canonical_model")
if st.session_state.get("fitted_model")!=choice:
    st.session_state["fits"]=st.session_state.get("fits",0)+1
    st.session_state["fitted_model"]=choice
st.write(st.session_state["fits"])
"""
    app=AppTest.from_string(script).run()
    assert not app.exception and app.session_state["fits"]==1
    app.radio[0].set_value("en").run()
    assert not app.exception and app.session_state["fits"]==1
    assert app.session_state["canonical_model"]=="Rasch"
