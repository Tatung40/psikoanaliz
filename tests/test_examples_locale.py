"""Canonical widget serialization and production callbacks; no scientific changes."""
from pathlib import Path
import pandas as pd
import pytest
from core import example_datasets as E
from ui import i18n
from ui import example_datasets_view as V

def test_every_formatted_example_title_and_both_locale_aliases_keep_ids():
    from tools.audit_i18n import has_turkish

    registry=E.registry()
    ids=tuple(registry)
    labels=V._example_labels(registry.values())
    canonicalize=i18n._choice_canonicalizer(ids,labels.__getitem__,frozenset())
    for dataset_id,spec in registry.items():
        tr=labels[dataset_id]
        en=i18n.translate(tr,"en")
        if spec.family=="gt":   # one data set per design, named by its data structure instead of a level
            assert tr.endswith(f" (N={spec.n}, k={spec.k})") and en.endswith(f" (N={spec.n}, k={spec.k})")
        else:
            expected_tr=("Temel","Gerçekçi","İleri")[spec.level]
            expected_en=("Basic","Realistic","Advanced")[spec.level]
            assert tr.endswith(f" — {expected_tr} (N={spec.n}, k={spec.k})")
            assert en.endswith(f" — {expected_en} (N={spec.n}, k={spec.k})")
        assert not has_turkish(en),en
        assert i18n.translate(tr,"tr")==tr
        assert i18n.translate(tr,"en",keep={tr})==tr  # a user-provided value remains verbatim
        assert canonicalize(en)==canonicalize(tr)==dataset_id


def test_reserialized_current_example_does_not_discard_analyses(monkeypatch):
    page="MTK: Python mirt 2PL"
    first,second=E.available(page)[:2]
    state={"nav_page":page}
    monkeypatch.setattr(V.st,"session_state",state)
    V.activate(first.id,page)
    result=object()
    state.update({"examples_pick_"+page:first.id,"fit_result":result})
    old=state["raw_df"]
    V._select_example(page)
    assert state["raw_df"] is old and state["fit_result"] is result
    state["examples_pick_"+page]=second.id
    V._select_example(page)
    assert state["_example_active"]==second.id and "fit_result" not in state


def test_actual_streamlit_stale_formatted_value_is_normalized_before_callback(monkeypatch):
    from streamlit.elements.widgets.selectbox import SelectboxSerde
    state={};seen=[]
    monkeypatch.setattr(V.st,"session_state",state)
    monkeypatch.setattr(i18n,"current",lambda:"en")
    monkeypatch.setattr(i18n,"protected",lambda:frozenset())
    options=("canonical_001","canonical_002")
    names=dict(zip(options,("Ana Sayfa","Veri Yükleme")))
    def raw(self,label,options,format_func=str,key=None,on_change=None,args=()):
        old=[names[o] for o in options]
        serde=SelectboxSerde(options,formatted_options=old,
            formatted_option_to_option_index={s:i for i,s in enumerate(old)},format_func=format_func)
        state[key]=serde.deserialize("Home")
        assert state[key]=="Home"  # actual Streamlit fallback which caused registry()[label]
        on_change(*args)
        return state[key]
    wrapped=i18n._wrap(raw,"selectbox")
    value=wrapped(object(),"Model",options,format_func=names.__getitem__,key="example",
                  on_change=lambda:seen.append(state["example"]))
    assert value==seen[0]==state["example"]=="canonical_001"

@pytest.mark.parametrize("locale",("tr","en"))
def test_activation_and_upload_keep_locale_and_correct_input_lifecycle(monkeypatch,locale):
    spec=next(d for d in E.registry().values() if d.family=="abc")
    state={i18n.LANGUAGE_KEY:locale,"nav_page":"3. Puanlama & Veri Hazırlama"}
    monkeypatch.setattr(V.st,"session_state",state)
    V.activate(spec.id,state["nav_page"])
    assert state[i18n.LANGUAGE_KEY]==locale and state["_example_active"]==spec.id
    expected=E.materialize(spec.id)
    pd.testing.assert_frame_equal(state["raw_df"],E.input_frame(expected))
    assert state["answer_key"]==expected["key"] and state["item_cols"]==expected["items"]
    uploaded=object();state["private_file_upload_3"]=uploaded
    V.own_file_changed("private_file_upload_3")
    assert state[i18n.LANGUAGE_KEY]==locale and state["private_file_upload_3"] is uploaded
    assert "_example_active" not in state and "raw_df" not in state


def test_irt_example_replaces_previous_column_widget_value(monkeypatch):
    route="MTK: Python mirt 2PL"
    first, second=E.available(route)[:2]
    state={i18n.LANGUAGE_KEY:"en", "nav_page":route}
    monkeypatch.setattr(V.st,"session_state",state)
    V.activate(first.id,route)
    first_columns=state["python_mirt_cols_2PL"]
    V.activate(second.id,route)
    assert first_columns!=state["python_mirt_cols_2PL"]
    assert state["python_mirt_cols_2PL"]==E.materialize(second.id)["items"]
    assert state[i18n.LANGUAGE_KEY]=="en"
