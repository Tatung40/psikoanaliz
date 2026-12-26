"""CI browser observability wrapper: executes the unmodified production app."""
import hashlib,json,os,pathlib,runpy,sys,uuid
ROOT=pathlib.Path(os.environ.get("EXAMPLE_APP_ROOT",pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import streamlit as st
import pandas as pd
import mirt
if not getattr(mirt.fit_mirt,"_locale_probe",False):
    real=mirt.fit_mirt
    def observed(*a,**k):
        st.session_state["_locale_fit_calls"]=st.session_state.get("_locale_fit_calls",0)+1
        return real(*a,**k)
    observed._locale_probe=True
    mirt.fit_mirt=observed
# Observe the actual callback's canonical argument and activation outcome.
from display_headings import install as install_plain_headings
install_plain_headings()  # same load order as app.py: before the ui package
from ui import example_datasets_view as examples
if not getattr(examples.activate,"_locale_probe",False):
    original_activate=examples.activate
    def observed_activate(dataset_id,page):
        try:
            return original_activate(dataset_id,page)
        finally:
            st.session_state["_locale_activation_trace"]={
                "canonical_id":dataset_id,"page":page,
                "dataset":st.session_state.get("_example_active"),
                "raw_present":st.session_state.get("raw_df") is not None}
    observed_activate._locale_probe=True
    examples.activate=observed_activate
render_id=uuid.uuid4().hex
runpy.run_path(str(ROOT/"app.py"),run_name="__main__")
def digest(frame):
    if frame is None:return None
    return hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).values.tobytes()).hexdigest()
fits={}
for key in list(st.session_state):
    value=st.session_state[key]
    if isinstance(value,dict) and "outcome" in value:
        outcome=value["outcome"]
        if hasattr(outcome,"fit") and hasattr(outcome.fit,"coef"):
            fits[key]=digest(outcome.fit.coef())
numeric={}
def walk(value,depth=0):
    if depth>4:return None
    if isinstance(value,(pd.DataFrame,pd.Series)):
        return digest(value) if isinstance(value,pd.DataFrame) else hashlib.sha256(pd.util.hash_pandas_object(value,index=True).values.tobytes()).hexdigest()
    if isinstance(value,dict):return {str(k):walk(v,depth+1) for k,v in value.items() if not isinstance(v,(bytes,str))}
    if hasattr(value,"fit") and hasattr(value.fit,"coef"):return digest(value.fit.coef())
    return None
for key in list(st.session_state):
    if any(part in str(key) for part in ("result","summary","_fit_")):
        numeric[str(key)]=walk(st.session_state[key])
snapshot=dict(render_id=render_id,activation=st.session_state.get("_locale_activation_trace"),
    selected=st.session_state.get("examples_pick_"+st.session_state.get("nav_page","")),
    numeric=numeric,locale=st.session_state.get("_presentation_locale"),dataset=st.session_state.get("_example_active"),
    route=st.session_state.get("nav_page"),raw=digest(st.session_state.get("raw_df")),
    scored=digest(st.session_state.get("scored_df")),items=st.session_state.get("item_cols"),
    fit_calls=st.session_state.get("_locale_fit_calls",0),fits=fits,
    fit_columns=st.session_state.get("python_mirt_cols_2PL"))
with st.container(key="locale_probe"):
    st.code(json.dumps(snapshot,ensure_ascii=False),language="json")
