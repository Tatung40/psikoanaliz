"""Production integration only: archived coefficients, actual scoring, zero item fits."""
import io,json,zipfile,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from tests.binary_methods_frozen import archived
import ui.irt_python_library_view as view

@pytest.mark.parametrize("model",["1PL","2PL","3PL","4PL"])
def test_selected_scores_reuse_items_and_session_cache(model,monkeypatch):
    import mirt
    data,out=archived(model)
    monkeypatch.setattr(mirt,"fit_mirt",lambda *a,**k:pytest.fail("Person switching recalibrated items"))
    monkeypatch.setattr(view.st,"session_state",{})
    x=data.to_numpy()[:12]
    ids=list(reversed(range(100,112)))
    saved=dict(key=("fixed",model),outcome=out)
    before={k:np.array(v,copy=True)for k,v in out.fit.model.parameters.items()}
    for method in ("EAP","MAP","MLE","WLE","EAPsum"):
        first=view._person_table(saved,x,model,ids,method)
        assert view._person_table(saved,x,model,ids,method)is first
        assert first.Birey.tolist()==ids
        if method!="EAP":assert first["Yöntem"].eq(method).all()
        for k,value in before.items():np.testing.assert_array_equal(out.fit.model.parameters[k],value)
    cached=view._person_table(saved,x,model,ids,"MAP")
    monkeypatch.setattr(view.st,"session_state",{})
    assert view._person_table(saved,x,model,ids,"MAP")is not cached

def test_cache_preserves_partial_masks_and_refusals(monkeypatch):
    data,out=archived()
    monkeypatch.setattr(view.st,"session_state",{})
    x=data.iloc[:3].to_numpy(float);x[0,::2]=np.nan;x[1,:]=np.nan;x[2,:]=0
    saved=dict(key=("missing",),outcome=out)
    for method in ("MAP","MLE","WLE"):
        people=view._person_table(saved,x,"2PL",["a","b","c"],method)
        assert people.Birey.tolist()==["a","b","c"]
        assert people.loc[1,["Yetenek (θ)","SH (θ)"]].isna().all()
        if method=="MLE":assert pd.isna(people.loc[2,"Yetenek (θ)"])
    with pytest.raises(ValueError,match="EAPsum"):
        view._person_table(saved,x,"2PL",["a","b","c"],"EAPsum")

def test_new_map_itemfit_never_exports_unvalidated_p(monkeypatch):
    from reports.irt_binary_report import descriptive_map_itemfit
    import core.irt_library_diagnostics as diagnostics
    raw=pd.DataFrame(dict(S_X2=[5.],p_value=[.3],p_value_adjusted=[.4],infit=[1.01]))
    monkeypatch.setattr(diagnostics,"library_itemfit",lambda *a,**k:raw.copy())
    _,out=archived("2PL","MAP")
    frame=descriptive_map_itemfit(out,np.array([[0,1]]))
    assert frame[["p_value","p_value_adjusted"]].isna().all().all()
    assert frame.infit.tolist()==raw.infit.tolist()
    assert raw.p_value.iloc[0]==.3
    assert view._additional_map(out)
    for model in ("3PL","4PL"):
        assert not view._additional_map(SimpleNamespace(model=model,estimation="MAP"))
    with pytest.raises(ValueError):descriptive_map_itemfit(SimpleNamespace(model="2PL",estimation="ML"),[])

def test_person_scoring_is_postprocess_but_item_map_is_primary():
    from core.academic_screen_results import primary
    assert not primary(dict(module="core.irt_binary_methods",function="person_scores"))
    assert primary(dict(module="core.irt_binary_item_map",function="fit_binary_item_map"))

def test_method_exports_and_word_use_actual_selected_scores(monkeypatch):
    from core.irt_binary_methods import person_scores
    from core.irt_python_mirt_report import build_report
    from reports.irt_binary_report import bundle,method_text,png_bytes
    from reports.irt_2pl_academic_docx import export_2pl_docx
    from docx import Document
    import reports.irt_binary_report as exports
    data,out=archived("2PL","MAP")
    people=person_scores(out,data.to_numpy()[:8],method="WLE",identifiers=["PARTIAL","engine"]+["Z"+str(i)for i in range(6)])
    report=build_report(out,model="2PL",items=data.columns)
    assert not report.errors,report.errors
    report.metadata["Birey kestirimi"]="WLE"
    # Generate the genuine selected-person plot once, reuse these bytes in the ZIP.
    image=png_bytes(report,people,"Theta dağılımı")
    assert image.startswith(b"\x89PNG")
    monkeypatch.setattr(exports,"png_bytes",lambda *a,**k:image)
    excel,archive=bundle(report,people,None,"MAP madde SH/GA kapalı")
    sheet=pd.read_excel(io.BytesIO(excel),sheet_name="Kisi_Yetenekleri")
    pd.testing.assert_frame_equal(sheet,people,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
    with zipfile.ZipFile(io.BytesIO(archive))as z:
        csv=pd.read_csv(z.open("tablolar/Kisi_Yetenekleri.csv"))
        pd.testing.assert_frame_equal(csv,people,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
        assert "Birey yöntemi: WLE"in z.read("2PL_yontem.txt").decode()
    text=method_text(report,None,people)
    assert "klasik ML model seçimi değildir"in text and "ağırlıklı amaç eğriliği değil"in text
    doc=Document(io.BytesIO(export_2pl_docx(out,list(data.columns),persons=people,person_method="WLE")))
    tables=[t for t in doc.tables if "Yöntem"in [c.text for c in t.rows[0].cells]]
    assert tables and any("WLE"in [c.text for c in t.rows[1].cells]for t in tables)
    text=' '.join(c.text for t in tables for row in t.rows for c in row.cells)
    assert "Z0"in text and "PARTIAL"in text and "engine"in text

def test_actual_script_replay_uses_selected_method_and_frozen_dependency(tmp_path,monkeypatch):
    import mirt
    from tests.binary_methods_frozen import install_cache
    from core import reproducible as base
    from ui.reproducible_capture import begin,replay_manifest,python_code,bundle
    data,_=archived("2PL")
    log=tmp_path/"calls.jsonl"
    original=install_cache(log)
    cached=mirt.fit_mirt
    mirt.fit_mirt=original
    monkeypatch.setattr(mirt,"fit_mirt",cached)
    try:
        monkeypatch.setattr(view.st,"session_state",{})
        rec=begin("binary-method-test")
        try:
            out=base.public_call("core.irt_python_mirt_adapter","fit_python_mirt",data.to_numpy(),model="2PL",n_quadpts=61)
            saved=dict(key=("replay",),outcome=out)
            people=view._person_table(saved,data.to_numpy(),"2PL",method="WLE")
        finally:base.finish()
        previous=rec
        for method in ("MAP","WLE"):
            rec=begin("binary-method-test",previous=previous)
            try:actual=view._person_table(saved,data.to_numpy(),"2PL",method=method)
            finally:base.finish()
            previous=rec
        assert actual is people
        manifest=replay_manifest(rec)
        assert not manifest["unsupported"],manifest["unsupported"]
        calls=[c for c in manifest["calls"]if c["module"]=="core.irt_binary_methods"]
        assert len(calls)==1
        code=python_code(manifest)
        assert code and "person_scores"in code and "WLE"in code
        with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as archive:archive.extractall(tmp_path)
        script=tmp_path/"analysis.py";script.write_text(code)
        namespace={"__name__":"__main__","__file__":str(script)}
        monkeypatch.setattr(sys,"argv",[str(script)])
        exec(compile(code,str(script),"exec"),namespace)
        pd.testing.assert_frame_equal(namespace["results"][-1],people)
        assert len(log.read_text().splitlines())==2  # initial cache lookup and replay; ZERO optimizations
    finally:mirt.fit_mirt=original

def _settings_app(model):
    from tests.binary_methods_frozen import archived
    from ui.irt_python_library_view import render
    data,_=archived(model)
    render(data,items=list(data.columns),model=model)

@pytest.mark.parametrize("model,profile",[("1PL","Ortak a"),("1PL","Sabit a = 1"),("2PL",None)])
def test_actual_map_controls_and_person_switch_do_not_refit(model,profile,tmp_path,monkeypatch):
    import mirt
    from tests.binary_methods_frozen import install_cache
    from streamlit.testing.v1 import AppTest
    from mirt.models.dichotomous import OneParameterLogistic
    log=tmp_path/"native-cache.jsonl"
    original=install_cache(log);cached=mirt.fit_mirt;mirt.fit_mirt=original
    monkeypatch.setattr(mirt,"fit_mirt",cached)
    # Export correctness is tested with actual files above; keep this routing test small.
    monkeypatch.setattr(view,"_charts",lambda *a,**k:None)
    word_people=[]
    monkeypatch.setattr(view,"_academic_word",lambda *a,**k:word_people.append(k.get("people")))
    monkeypatch.setattr(view,"_binary_extras",lambda *a,**k:None)
    app=AppTest.from_function(_settings_app,args=(model,)).run(timeout=30)
    assert not app.exception,app.exception
    assert app.radio(key=f"python_mirt_estimation_{model}").value=="ML"
    assert app.radio(key=f"python_mirt_person_method_{model}").value=="EAP"
    if profile is not None:app.radio(key="python_mirt_profile_1PL").set_value(profile).run(timeout=30)
    app.radio(key=f"python_mirt_estimation_{model}").set_value("MAP").run(timeout=30)
    app.button(key=f"python_mirt_start_{model}").click().run(timeout=60)
    assert not app.exception,app.exception
    saved=app.session_state[f"python_mirt_fit_{model}"]
    assert saved["outcome"].estimation=="MAP"
    assert isinstance(saved["outcome"].fit.model,OneParameterLogistic)==(profile=="Sabit a = 1")
    fitted=saved["outcome"]
    count=len(log.read_text().splitlines())
    assert count==1
    assert word_people[-1] is not None  # optional exports cannot erase valid person results
    app.radio(key=f"python_mirt_person_method_{model}").set_value("WLE").run(timeout=60)
    assert not app.exception,app.exception
    assert app.session_state[f"python_mirt_fit_{model}"]["outcome"]is fitted
    assert len(log.read_text().splitlines())==count

def test_shared_word_and_script_follow_person_method_without_refitting(tmp_path,monkeypatch):
    import mirt
    from streamlit.testing.v1 import AppTest
    from tests.binary_methods_frozen import install_cache
    data,_=archived("1PL")
    log=tmp_path/"lookups.jsonl"
    original=install_cache(log);cached=mirt.fit_mirt;mirt.fit_mirt=original
    monkeypatch.setattr(mirt,"fit_mirt",cached)
    page="MTK: Python mirt 1PL"
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=120)
    for k,v in dict(raw_df=data,scored_df=data.copy(),item_cols=list(data),id_col=None,
                    group_col=None,is_dichotomous=True,nav_page=page).items():app.session_state[k]=v
    app.run()
    app.radio(key="python_mirt_estimation_1PL").set_value("MAP").run()
    app.button(key="python_mirt_start_1PL").click().run()
    assert not app.exception,app.exception
    fitted=app.session_state["python_mirt_fit_1PL"]["outcome"]
    before=app.session_state["_academic_history"][page]["docx"]
    for method in ("WLE","EAP"):
        app.radio(key="python_mirt_person_method_1PL").set_value(method).run()
        assert not app.exception,app.exception
        assert app.session_state["python_mirt_fit_1PL"]["outcome"]is fitted
        assert app.session_state["_repro_history"].manifest()["status"]=="GENERATED / UNVERIFIED"
        assert "docx"in app.session_state["_academic_history"][page]
    assert len(log.read_text().splitlines())==1
    app.radio(key="python_mirt_estimation_1PL").set_value("ML").run()
    assert not app.exception,app.exception
    assert not {d.key for d in app.get("download_button")}&{"academic_word","repro_py","repro_zip"}
