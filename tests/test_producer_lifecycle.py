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
    assert len(view.st.session_state['python_mirt_person_scores'])==1
    assert len(view.st.session_state['python_mirt_person_score_sources'])==1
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
    # Execute the actual downloadable recipe; reuse its immutable native dependency.
    namespace=_execute_downloaded_recipe(rec,tmp_path/"offline",monkeypatch)
    expected=list(app.session_state["python_mirt_person_scores"].values())[-1]
    candidates=[v for v in namespace["results"]if isinstance(v,pd.DataFrame)and"Yetenek (θ)"in v]
    assert candidates
    pd.testing.assert_frame_equal(candidates[-1],expected,check_exact=False,rtol=1e-12,atol=1e-12)
    assert len(log.read_text().splitlines())==2  # one server call, one explicit offline replay call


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

def _execute_downloaded_recipe(rec,folder,monkeypatch):
    import io,sys,zipfile
    from ui.reproducible_capture import replay_manifest,python_code,bundle
    folder.mkdir(parents=True)
    manifest=replay_manifest(rec);code=python_code(manifest)
    assert code and not manifest["unsupported"]
    with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as archive:archive.extractall(folder)
    script=folder/"analysis.py";script.write_text(code)
    namespace={"__name__":"__main__","__file__":str(script)}
    with monkeypatch.context()as local:
        local.setattr(sys,"argv",[str(script)])
        exec(compile(code,str(script),"exec"),namespace)
    return namespace

@pytest.mark.parametrize("kind",["PCM","MIRT"])
def test_nonbinary_first_producer_survives_interrupted_page_and_replays(kind,tmp_path,monkeypatch):
    import functools
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from core.example_datasets import registry
    from tests.test_reproducible_page_reruns import _state
    if kind=="PCM":
        page="MTK: Çok Kategorili B14"
        dataset=next(v.id for v in registry().values()if v.family=="irt"and v.model=="PCM"and v.level==0)
        button="b14_run"
        import core.irt_python_mirt_parameters as module
        name="coef_with_se_table"
    else:
        page="Çok Boyutlu MTK (MIRT)"
        dataset=next(v.id for v in registry().values()if v.family=="mirt"and v.model=="2PL"and v.level==0)
        button="md_run"
        import ui.irt_multidim_view as module
        name="displayed"
    calls=[];native=mirt.fit_mirt
    @functools.wraps(native)
    def tracked(*a,**kw):
        calls.append(kw.get("model"));return native(*a,**kw)
    monkeypatch.setattr(mirt,"fit_mirt",tracked)
    interrupted=[];original=getattr(module,name)
    @functools.wraps(original)
    def interrupt(*a,**kw):
        if not interrupted:
            interrupted.append(True)
            view.st.rerun()
        return original(*a,**kw)
    monkeypatch.setattr(module,name,interrupt)
    state=_state(dataset,page)
    if kind=="PCM":state.update(b14_model="PCM",b14_person_method="WLE")
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=180)
    for k,v in state.items():app.session_state[k]=v
    app.run();app.button(key=button).click().run()
    assert interrupted==[True]
    assert not app.exception,app.exception
    rec=app.session_state["_repro_history"]
    assert not rec.errors,rec.errors
    assert rec.manifest()["status"]=="GENERATED / UNVERIFIED"
    assert {"academic_word","repro_py","repro_zip"}<={d.key for d in app.get("download_button")}
    assert len(calls)==1
    namespace=_execute_downloaded_recipe(rec,tmp_path/"offline",monkeypatch)
    assert len(calls)==2  # a fresh script executes its one real calibration, never duplicate producers
    if kind=="PCM":
        expected=next(v for v in rec.keep if isinstance(v,pd.DataFrame)and"Yetenek (θ)"in v)
        actual=next(v for v in namespace["results"]if isinstance(v,pd.DataFrame)and"Yetenek (θ)"in v)
        pd.testing.assert_frame_equal(actual,expected,check_exact=False,rtol=0,atol=1e-8)  # existing deterministic replay contract
    else:
        expected=app.session_state["mirt_multidim_result"]["result"]["tables"]["EAP"]
        replayed=next(v for v in reversed(namespace["results"])if isinstance(v,dict)and"tables"in v)
        pd.testing.assert_frame_equal(replayed["tables"]["EAP"],expected,check_exact=False,rtol=0,atol=1e-8)

def test_display_only_cache_handoff_keeps_genuine_opaque_parent_fields(scored):
    data,out,parent,log=scored;saved={"key":("same",),"outcome":out}
    first=begin("producer-lifecycle",previous=parent)
    try:people=view._person_table(saved,data.to_numpy(),out.model,method="WLE")
    finally:R.finish()
    middle=begin("producer-lifecycle",previous=first)
    try:R.displayed(people)  # cached view displays a child; the fit remains in the UI cache
    finally:R.finish()
    assert sum(c["function"]=="fit_python_mirt"for c in middle.calls)==1
    for value in (out,out.fit,out.fit.model):
        assert id(value) in middle.references,(type(value),middle.calls)
    leaf=middle.references[id(out.fit.model)]
    assert R.decode({"@":"ref","path":leaf},[out]) is out.fit.model
    current=begin("producer-lifecycle",previous=middle)
    try:
        actual=R.public_call("core.irt_binary_methods","person_scores",out,data.to_numpy(),method="MAP")
        manifest(current)
    finally:R.finish()
    assert len(actual)==len(data)
    assert len(log.read_text().splitlines())==1


def test_imported_parent_does_not_revalidate_mutated_child_snapshots():
    data=pd.DataFrame({"x":[1.0,2.0]})
    def actual_producer(responses):
        return {"table":responses.copy()}
    source=R.Recorder("producer-lifecycle")
    actual=source.invoke(actual_producer,(data,),{})
    original_snapshot=source.references[id(actual["table"])]["snapshot"]
    actual["table"].iloc[0,0]=99.0
    target=R.Recorder("producer-lifecycle")
    index=target._import_call(0,source)
    assert index==0 and len(target.calls)==1
    assert target.references[id(actual)]==[0]
    assert id(actual["table"]) not in target.references
    assert source.references[id(actual["table"])]["snapshot"]==original_snapshot
