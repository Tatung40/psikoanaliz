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
