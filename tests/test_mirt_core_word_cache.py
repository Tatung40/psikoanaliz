"""No-fit reproduction of imported MIRT report references changing Word metadata.

Toy producer objects exercise recording only; no real calibration or new
psychometric evidence is produced.
"""
from copy import deepcopy
import pytest
import pandas as pd
from core import reproducible as R
from core.academic_screen_results import adapt_screen,roots


@pytest.mark.parametrize("live_parent", [True, False])
def test_cached_mirt_report_cannot_add_null_producer_to_word_settings(live_parent):
    page="Çok Boyutlu MTK (MIRT)"
    data=pd.DataFrame({"M1":[0,1,0,1],"M2":[1,0,1,0]})
    frame=pd.DataFrame({"Item":["M1","M2"],"a1":[1.,0.],"a2":[0.,1.],"d":[.1,-.1]})
    def producer(data,model):
        return {"coded":data.copy(),"model":model}
    def derived(outcome):
        return {"metadata":{"Converged":True},"tables":{"Parameters":frame.copy()}}
    original=R.Recorder(page)
    outcome=original.invoke(producer,(data,"2PL"),{},identity=("core.irt_multidim","fit"))
    result=original.invoke(derived,(outcome,),{},identity=("core.irt_multidim","report"))
    before=adapt_screen(page,original,[("Parameters",result["tables"]["Parameters"])],{},[],data)
    # PR253 restores live genuine parents without fitting. Historical recipe-only
    # captures can still lack a live parent; neither case may add null settings.
    source=original
    if not live_parent:
        source=R.Recorder(page)
        source.calls=deepcopy(original.calls)
        R._remember(result,[1],source.references,source.keep)
    cached=R.Recorder(page,previous=source)
    index=cached._import_call(1,source)
    R._remember(result,[index],cached.references,cached.keep)
    if live_parent:
        assert roots(cached)[0] is outcome  # actual original product, not a reconstructed fit
    else:
        assert 0 not in roots(cached)
    assert roots(cached)[1] is result
    after=adapt_screen(page,cached,[("Parameters",result["tables"]["Parameters"])],{},[],data)
    assert before==after
    assert before["metadata"]["settings"]==[{"API":"core.irt_multidim.fit","ayarlar":{"model":"2PL"}}]
    # Exact output changes still invalidate the academic envelope.
    changed=frame.copy();changed.loc[0,"d"]+=.01
    assert after!=adapt_screen(page,cached,[("Parameters",changed)],{},[],data)


def test_fresh_identical_word_reuses_content_cache_and_changes_invalidate(monkeypatch):
    """Fresh producer classification cannot defeat exact session/content caching."""
    from copy import deepcopy
    from types import SimpleNamespace
    import ui.academic_word as word
    import reports.academic_docx as docx
    session={};built=[];current={"tables":{"Parameters":[{"a":1.0}]},"provenance":{}}
    monkeypatch.setattr(word.st,"session_state",session)
    monkeypatch.setattr(word.st,"markdown",lambda *a,**k:None)
    monkeypatch.setattr(word.st,"download_button",lambda *a,**k:None)
    monkeypatch.setattr(word,"adapt_screen",lambda *a,**k:deepcopy(current))
    monkeypatch.setattr(word,"convergence",lambda recorder:True)
    def build(result,**kwargs):
        built.append(deepcopy(result))
        return ("DOCX-"+str(len(built))).encode()
    monkeypatch.setattr(docx,"build_academic_docx",build)
    recorder=SimpleNamespace(calls=[{"module":"core.irt_multidim","function":"fit"}],imported={},errors=[])
    page="Çok Boyutlu MTK (MIRT)"
    def render(data="dataset-1",model="2PL"):
        word.CTX.set(dict(page=page,source=None,data_key=data,widgets={"model":model},
            view_widgets={"model":model},tables=[],metrics={},notes=[],figures=[],plotly=[],existing=[]))
        word.finish(recorder)
        return word.st.session_state["_academic_history"][page]["docx"]
    first=render()
    assert render() is first and len(built)==1
    current["tables"]["Parameters"][0]["a"]=1.1
    changed=render()
    assert changed is not first and len(built)==2
    assert render() is changed and len(built)==2
    assert render(model="GRM") is not changed and len(built)==3
    assert render(data="dataset-2",model="GRM")!=changed and len(built)==4
    # Identical content in another session must not use the first session's bytes.
    monkeypatch.setattr(word.st,"session_state",{})
    assert render(data="dataset-2",model="GRM")!=session["_academic_history"][page]["docx"]
    assert len(built)==5
