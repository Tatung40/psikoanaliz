"""Actual archived model objects exercise provenance; no calibration optimization."""
import dataclasses
import numpy as np
import pandas as pd
import pytest
import mirt
from core import reproducible as R
from ui.reproducible_capture import begin
import ui.irt_python_library_view as view
from tests.binary_methods_frozen import archived,install_cache

@pytest.fixture
def scored(monkeypatch,tmp_path,request):
    profile=getattr(request,"param","2PL")
    model="1PL" if profile=="1PL_common" else profile
    common=profile=="1PL_common"
    data,_=archived(model,common=common);log=tmp_path/"item-calls.jsonl"
    original=install_cache(log);cached=mirt.fit_mirt;mirt.fit_mirt=original
    monkeypatch.setattr(mirt,"fit_mirt",cached)
    monkeypatch.setattr(view.st,"session_state",{})
    parent=begin("producer-lifecycle")
    try:
        out=R.public_call("core.irt_python_mirt_adapter","fit_python_mirt",data.to_numpy(),model=model,common_discrimination=common,n_quadpts=61)
    finally:R.finish()
    yield data,out,parent,log
    R.finish()

def manifest(rec):
    result=rec.manifest()
    assert not result["unsupported"],result["unsupported"]
    calls=result["calls"]
    assert sum(c["function"]=="fit_python_mirt" for c in calls)==1
    assert sum(c["function"] in ("person_scores","binary_person_abilities") for c in calls)==1
    score=next(c for c in calls if c["function"] in ("person_scores","binary_person_abilities"))
    args=score["arguments"]
    assert any(v.get("@")=="ref" for _,v in args["values"] if isinstance(v,dict))
    return result

@pytest.mark.parametrize("scored",["1PL","1PL_common","2PL","3PL","4PL"],indirect=True)
@pytest.mark.parametrize("method",["EAP","MAP","MLE","WLE","EAPsum"])
def test_genuine_cached_scores_restore_one_fit_and_do_not_copy_historical_errors(scored,method):
    data,out,parent,log=scored;saved={"key":("same",),"outcome":out}
    first=begin("producer-lifecycle",previous=parent)
    try:people=view._person_table(saved,data.to_numpy(),out.model,method=method)
    finally:R.finish()
    cache=view.st.session_state["python_mirt_person_score_sources"]
    for key in cache:cache[key]=(first,("obsolete previous capture failure",))
    second=begin("producer-lifecycle")
    try:
        actual=view._person_table(saved,data.to_numpy(),out.model,method=method)
        assert actual is people
        manifest(second)
    finally:R.finish()
    assert len(log.read_text().splitlines())==1

def test_orphaned_person_cache_recomputes_only_postprocessing_after_genuine_fit_restored(scored):
    data,out,parent,log=scored;saved={"key":("same",),"outcome":out}
    orphan=begin("producer-lifecycle")  # deliberately no calibration producer in this historical run
    try:people=view._person_table(saved,data.to_numpy(),"2PL",method="WLE")
    finally:R.finish()
    assert any("PythonMirtResult: no faithful public serialization" in e for e in orphan.errors)
    assert id(people) not in orphan.references
    current=begin("producer-lifecycle",previous=parent)
    try:
        R.displayed(out)
        actual=view._person_table(saved,data.to_numpy(),"2PL",method="WLE")
        assert actual is not people
        pd.testing.assert_frame_equal(actual,people)
        manifest(current)
    finally:R.finish()
    assert orphan.errors  # negative evidence is not erased
    assert len(log.read_text().splitlines())==1

def test_missing_actual_calibration_producer_still_blocks_exports(scored):
    data,out,parent,log=scored;saved={"key":("same",),"outcome":out}
    for _ in range(2):
        current=begin("producer-lifecycle")
        try:
            view._person_table(saved,data.to_numpy(),"2PL",method="MAP")
            assert current.errors
            assert current.manifest()["status"]=="UNSUPPORTED"
            assert R.python_code(current.manifest()) is None
        finally:R.finish()
    assert len(log.read_text().splitlines())==1

def test_mutated_cache_does_not_get_false_producer_and_current_errors_remain(scored):
    data,out,parent,log=scored;saved={"key":("same",),"outcome":out}
    first=begin("producer-lifecycle",previous=parent)
    try:people=view._person_table(saved,data.to_numpy(),"2PL",method="WLE")
    finally:R.finish()
    expected=people.copy(deep=True);people.loc[0,"Yetenek (θ)"]=12345.
    current=begin("producer-lifecycle",previous=parent)
    try:
        R.displayed(out);current.errors.append("genuine unresolved current error")
        actual=view._person_table(saved,data.to_numpy(),"2PL",method="WLE")
        assert actual is not people
        pd.testing.assert_frame_equal(actual,expected)
        assert current.errors==["genuine unresolved current error"]
        assert current.manifest()["status"]=="UNSUPPORTED"
    finally:R.finish()
    assert len(log.read_text().splitlines())==1

def test_new_fit_identity_never_uses_old_person_table(scored):
    data,out,parent,log=scored;saved={"key":("same",),"outcome":out}
    first=view._person_table(saved,data.to_numpy(),"2PL",method="WLE")
    replaced=dataclasses.replace(out,fit=dataclasses.replace(out.fit))
    second=view._person_table(dict(saved,outcome=replaced),data.to_numpy(),"2PL",method="WLE")
    assert second is not first
    pd.testing.assert_frame_equal(second,first)
    assert len(log.read_text().splitlines())==1

def test_switching_back_reuses_actual_calibration_in_replay_chain(scored):
    data,out,parent,log=scored;saved={"key":("same",),"outcome":out}
    previous=parent
    tables=[]
    for method in ("WLE","MAP","WLE"):
        current=begin("producer-lifecycle",previous=previous)
        try:
            R.displayed(out)  # same order as the real production render()
            tables.append(view._person_table(saved,data.to_numpy(),out.model,method=method))
            manifest(current)
        finally:R.finish()
        previous=current
    assert tables[0] is tables[-1]
    assert len(log.read_text().splitlines())==1

def test_distinct_fits_are_never_deduplicated_by_equal_arguments(scored):
    data,out,parent,log=scored;saved={"key":("same",),"outcome":out}
    first=begin("producer-lifecycle",previous=parent)
    try:people=view._person_table(saved,data.to_numpy(),out.model,method="WLE")
    finally:R.finish()
    second=begin("producer-lifecycle")
    try:
        other=R.public_call("core.irt_python_mirt_adapter","fit_python_mirt",data.to_numpy(),model=out.model,n_quadpts=61)
        assert other is not out
        assert R.restore_cached_producer(people,first)
        assert sum(c["function"]=="fit_python_mirt" for c in second.calls)==2
        assert not second.errors
    finally:R.finish()
    assert len(log.read_text().splitlines())==2

def test_report_bundle_follows_actual_new_fit_not_just_equal_settings(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    data,_=archived("2PL");log=tmp_path/"lookups.jsonl"
    original=install_cache(log);cached=mirt.fit_mirt;mirt.fit_mirt=original
    monkeypatch.setattr(mirt,"fit_mirt",cached)
    page="MTK: Python mirt 2PL"
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=120)
    for k,v in dict(raw_df=data,scored_df=data.copy(),item_cols=list(data),id_col=None,group_col=None,is_dichotomous=True,nav_page=page,python_mirt_person_method_2PL="WLE").items():
        app.session_state[k]=v
    app.run()
    app.button(key="python_mirt_start_2PL").click().run()
    assert not app.exception,app.exception
    first=app.session_state["python_mirt_fit_2PL"]["outcome"]
    old_people=app.session_state["python_mirt_bundle"]["2PL"]["persons"]
    app.button(key="python_mirt_start_2PL").click().run()
    assert not app.exception,app.exception
    saved=app.session_state["python_mirt_fit_2PL"]
    assert saved["outcome"].fit is not first.fit
    current=app.session_state["python_mirt_bundle"]["2PL"]["persons"]
    assert current is not old_people
    assert app.session_state["_repro_history"].manifest()["status"]=="GENERATED / UNVERIFIED"
    assert len(log.read_text().splitlines())==2  # exactly one lookup for each explicit Calculate click
    assert {"python_mirt_bundle_xlsx_2PL","python_mirt_bundle_zip_2PL","python_mirt_2pl_academic_word","repro_py","repro_zip"}<={d.key for d in app.get("download_button")}

@pytest.mark.parametrize("model,estimation,method,profile",[
    ("2PL","ML","EAP",None),("2PL","ML","MAP",None),("2PL","ML","MLE",None),
    ("2PL","ML","WLE",None),("2PL","ML","EAPsum",None),
    ("1PL","MAP","EAP","Ortak a"),("1PL","MAP","EAP","Sabit a = 1"),
    ("2PL","MAP","EAP",None),("4PL","ML","WLE",None)])
def test_first_click_survives_rerun_after_fit_before_page_finish(model,estimation,method,profile,tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    data,_=archived(model,estimation,profile=="Ortak a")
    log=tmp_path/"lookups.jsonl"
    original=install_cache(log);cached=mirt.fit_mirt;mirt.fit_mirt=original
    monkeypatch.setattr(mirt,"fit_mirt",cached)
    import ui.academic_word as word
    matcher=word._resumed_current
    def inspect_inputs(rec,ctx,material):
        result=matcher(rec,ctx,material)
        if not result and material:
            import json
            print("INPUT_MATCH_TRACE="+json.dumps({"recovered":getattr(rec,"recovered_inputs",{}),"current_data":ctx["data_key"],"current_widgets":ctx["widgets"],"material":[[i,c["function"]]for i,c in material]},default=str),flush=True)
        return result
    monkeypatch.setattr(word,"_resumed_current",inspect_inputs)
    interrupted=[];displayed=view.record_displayed
    def interrupt(*values):
        if any(getattr(v,"engine",None)=="python_mirt"for v in values) and not interrupted:
            import json
            current=R._ACTIVE.get()
            print("INTERRUPTED_CONTEXT_TRACE="+json.dumps({"source_context":getattr(current,"input_context",None),"finished":getattr(current,"finished",None),"recovered":getattr(current,"recovered_inputs",{}),"imported":list(current.imported.values()),"calls":[c["function"]for c in current.calls]},default=str),flush=True)
            interrupted.append(True)
            view.st.rerun()  # the real producer returned, but page-end capture never ran
        return displayed(*values)
    monkeypatch.setattr(view,"record_displayed",interrupt)
    page="MTK: Python mirt "+model
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=180)
    state=dict(raw_df=data,scored_df=data.copy(),item_cols=list(data),id_col=None,group_col=None,is_dichotomous=True,nav_page=page)
    state["python_mirt_person_method_"+model]=method
    state["python_mirt_estimation_"+model]=estimation
    if profile:state["python_mirt_profile_1PL"]=profile
    for k,v in state.items():app.session_state[k]=v
    app.run()
    app.button(key="python_mirt_start_"+model).click().run()
    assert interrupted==[True]
    assert not app.exception,app.exception
    rec=app.session_state["_repro_history"];manifest=rec.manifest()
    assert not rec.errors,rec.errors
    assert manifest["status"]=="GENERATED / UNVERIFIED",manifest["unsupported"]
    assert sum(c["function"]=="fit_python_mirt" or c["function"]=="fit_binary_item_map"for c in manifest["calls"])==1
    keys={d.key for d in app.get("download_button")}
    word="python_mirt_2pl_academic_word" if model=="2PL" else "academic_word"
    assert {word,"repro_py","repro_zip","python_mirt_persons_csv_"+model,"python_mirt_persons_xlsx_"+model}<=keys
    assert len(log.read_text().splitlines())==1
    if model=="4PL":
        assert app.session_state["python_mirt_fit_4PL"]["refinement_4pl_ml"] is not None

def test_resumed_primary_cannot_authorize_changed_inputs_or_model_settings(monkeypatch):
    from ui.academic_word import _resumed_current
    data,_=archived("2PL")
    original=install_cache();cached=mirt.fit_mirt;mirt.fit_mirt=original
    monkeypatch.setattr(mirt,"fit_mirt",cached)
    parent=begin("producer-lifecycle")
    parent.input_context={"page":"producer-lifecycle","data_key":"actual-data","widgets":{"estimator":"ML","items":["A","B"]}}
    out=R.public_call("core.irt_python_mirt_adapter","fit_python_mirt",data.to_numpy(),model="2PL",n_quadpts=61)
    # Simulate next-run UI emitted before academic begin, after the real call.
    parent.input_context["widgets"]["examples_pick_outside_analysis"]=None
    current=begin("producer-lifecycle",previous=parent)  # no finish for interrupted parent
    try:R.displayed(out)
    finally:R.finish()
    material=[(i,c)for i,c in enumerate(current.calls)if c["function"]=="fit_python_mirt"]
    ctx={"page":"producer-lifecycle","data_key":"actual-data","widgets":{"estimator":"ML","items":["A","B"],"postfit_control":"new result view"}}
    assert _resumed_current(current,ctx,material)
    assert not _resumed_current(current,dict(ctx,data_key="changed-data"),material)
    assert not _resumed_current(current,dict(ctx,page="different-page"),material)
    assert not _resumed_current(current,dict(ctx,widgets=dict(ctx["widgets"],estimator="MAP")),material)
    assert not _resumed_current(current,dict(ctx,widgets=dict(ctx["widgets"],items=["B","A"])),material)

def test_eap_postprocessing_is_never_a_new_item_calibration():
    from core.academic_screen_results import primary
    assert not primary({"module":"core.irt_binary_persons","function":"binary_person_abilities"})
    assert primary({"module":"core.irt_python_mirt_adapter","function":"fit_python_mirt"})
    assert primary({"module":"core.irt_binary_item_map","function":"fit_binary_item_map"})
