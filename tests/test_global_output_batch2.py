"""Fixed-point R evidence and real RSM first-click exports; no new R fitting."""
from pathlib import Path
import copy,io,json,os,subprocess,sys,zipfile
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
PROOF=ROOT/"validation/global_output_batch2/RSM_EVIDENCE.json"

def evidence():
    return json.loads(PROOF.read_text())

def fixed():
    a=evidence();p=json.loads(a["files"]["point.json"])
    x=pd.read_csv(io.StringIO(a["files"]["responses.csv"])).to_numpy(float)
    obs=np.isfinite(x);keep=obs.any(1)
    return dict(model="RSM",converged=True,sd=p["sigma"],C=4,
                delta=np.array(p["delta"]),tau=np.array(p["tau"]),
                steps=np.array(p["delta"])[:,None]+np.array(p["tau"])[None,:],
                x=np.where(obs[keep],x[keep],0),obs=obs[keep],kept_rows=keep),x

@pytest.mark.parametrize("method,api",[("MAP","MAP"),("MLE","ML"),("EAPsum","EAPsum")])
def test_actual_r_fixed_reference_and_no_item_refit(method,api,monkeypatch):
    import mirt
    from core.irt_rsm_person_methods import person_scores,supported_methods
    assert supported_methods()==("MAP","MLE","EAPsum")
    f,x=fixed()
    if method=="EAPsum":
        f["x"]=f["x"][:34];f["obs"]=f["obs"][:34];f["kept_rows"]=np.ones(34,bool);x=x[:34]
    original=copy.deepcopy(f)
    def forbidden(*a,**k):raise AssertionError("Person scoring recalibrated items")
    monkeypatch.setattr(mirt,"fit_mirt",forbidden)
    ids=["synthetic-"+str(i)for i in range(len(x))]
    got=person_scores(f,method=method,identifiers=ids)
    assert got["Birey"].tolist()==ids
    expected=pd.read_csv(io.StringIO(evidence()["files"]["R_"+api+".csv"]))
    expected.index=expected["row"].astype(int)-1
    for i,row in expected.iterrows():
        if i>=len(got):continue
        if np.isfinite(row.theta)and not(method=="MLE"and i in(32,33)):
            assert abs(got.loc[i,"Yetenek (θ)"]-row.theta)<=1e-3
            assert abs(got.loc[i,"SH (θ)"]-row.uncertainty)<=1e-5+.001*abs(row.uncertainty)
    if method!="EAPsum":
        assert got.loc[38,["Yetenek (θ)","SH (θ)"]].isna().all()
        assert got.loc[34:37,"Gözlenen madde"].between(1,7).all()
    if method=="MLE":assert got.loc[[32,33],["Yetenek (θ)","SH (θ)"]].isna().all().all()
    for k,v in f.items():
        if isinstance(v,np.ndarray):np.testing.assert_equal(v,original[k])
        else:assert v==original[k]

def test_missing_refusal_identity_and_nonconvergence():
    from core.irt_rsm_person_methods import person_scores
    f,x=fixed()
    outside=copy.deepcopy(f);outside["sd"]+=.01
    with pytest.raises(ValueError,match="EAPsum"):person_scores(outside,method="EAPsum")
    with pytest.raises(ValueError,match="kimlik"):person_scores(f,identifiers=["same"]*len(x))
    f["converged"]=False
    with pytest.raises(ValueError,match="Yakınsamış"):person_scores(f)

def test_scoring_is_postprocessing_and_proof_travels_in_runtime():
    from core.academic_screen_results import primary
    from core.reproducible import _runtime_assets
    call=dict(module="core.irt_rsm_person_methods",function="person_scores")
    assert not primary(call)
    assert PROOF in _runtime_assets([call])

def test_analysis_fit_routing_does_not_duplicate_rsm(monkeypatch):
    import ui.irt_rsm_view as v
    calls=[]
    f=dict(spec="opaque",model="RSM")
    monkeypatch.setattr(v.R,"fit",lambda *a,**k:(calls.append("RSM")or f))
    monkeypatch.setattr(v.R,"persons",lambda x:pd.DataFrame())
    monkeypatch.setattr(v.R,"item_fit",lambda x:pd.DataFrame())
    monkeypatch.setattr(v.R,"rsm_vs_pcm",lambda *a,**k:(calls.extend(["RSM","PCM"])or dict(rsm=f,LR=0,df=1,p=1,valid=True,note="",table=pd.DataFrame())))
    v._analyse(pd.DataFrame(), "rasch",41,False);assert calls==["RSM"]
    calls.clear();v._analyse(pd.DataFrame(),"rasch",41,True);assert calls==["RSM","PCM"]

def test_actual_first_click_word_scripts_and_person_switch_no_refit(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from core import irt_rsm as rsm
    from ui.reproducible_capture import replay_manifest,python_code,bundle
    from core import reproducible as capture
    data=pd.read_csv(io.StringIO(evidence()["files"]["data.csv"]))
    data.insert(0,"ID",["synthetic-"+str(i)for i in range(len(data))])
    page="MTK: RSM";calls=[];raw=rsm.minimize
    def counted(*a,**k):
        calls.append(1);return raw(*a,**k)
    # Observe the real fit without substituting a calibrated result.
    monkeypatch.setattr(rsm,"minimize",counted)
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240)
    for k,v in dict(raw_df=data,scored_df=data.copy(),item_cols=list(data)[1:],id_col="ID",
                    group_col=None,is_dichotomous=False,nav_page=page,
                    rsm_person_method="MAP",rsm_lr=False).items():app.session_state[k]=v
    app.run();app.button(key="rsm_run").click().run()
    assert not app.exception,app.exception
    assert len(calls)==1
    fitted=app.session_state["rsm_request"]["result"]["fit"]
    recorder=app.session_state["_repro_history"]
    assert not recorder.errors,recorder.errors
    m=replay_manifest(recorder);assert not m["unsupported"],m["unsupported"]
    scoring=next(c for c in m["calls"]if c["module"]=="core.irt_rsm_person_methods"and c["function"]=="person_scores")
    assert dict(scoring["arguments"]["values"])["f"]["@"]=="ref"
    keys={d.key for d in app.get("download_button")}
    assert {"rsm_xlsx","rsm_csv_persons","academic_word","repro_py","repro_zip"}<=keys
    doc=app.session_state["_academic_history"][page]["docx"]
    with zipfile.ZipFile(io.BytesIO(doc))as z:
        assert "MAP" in z.read("word/document.xml").decode()
    code=python_code(m);assert code
    with zipfile.ZipFile(io.BytesIO(bundle(m,code)))as z:
        assert "runtime/validation/global_output_batch2/RSM_EVIDENCE.json"in z.namelist()
        z.extractall(tmp_path)
    score_index=next(i for i,c in enumerate(m["calls"])if c["module"]=="core.irt_rsm_person_methods"and c["function"]=="person_scores")
    (tmp_path/"analysis.py").write_text(code+"\nresults["+str(score_index)+"].to_csv('replayed_people.csv',index=False)\n")
    run=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=240)
    assert run.returncode==0,run.stderr[-4000:]
    first_cache=app.session_state["rsm_request"]["conditional_person_cache"]
    original_people=next(v["table"]for k,v in first_cache.items()if k[0]=="MAP")
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/"replayed_people.csv"),original_people,check_dtype=False,rtol=1e-8,atol=1e-8)
    for method in("MLE","EAPsum","MAP"):
        app.radio(key="rsm_person_method").set_value(method).run()
        assert not app.exception,app.exception
        assert len(calls)==1
        assert app.session_state["rsm_request"]["result"]["fit"]is fitted
        assert not app.session_state["_repro_history"].errors
        table=app.session_state["rsm_request"]["conditional_person_cache"]
        actual=next(v["table"]for k,v in table.items()if k[0]==method)
        assert actual["Birey"].tolist()==data.ID.tolist()
    unchanged=app.session_state["_academic_history"][page]["docx"]
    app.run();assert app.session_state["_academic_history"][page]["docx"]is unchanged

def test_missing_person_exports_and_sum_refusal_are_not_stale(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from core import irt_rsm as rsm
    data=pd.read_csv(io.StringIO(evidence()["files"]["data.csv"]))
    data.iloc[0,0]=np.nan;data.loc[len(data)]=np.nan
    data.insert(0,"ID",["case-"+str(i)for i in range(len(data))])
    calls=[];raw=rsm.minimize
    def counted(*a,**k):calls.append(1);return raw(*a,**k)
    monkeypatch.setattr(rsm,"minimize",counted)
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240)
    for k,v in dict(raw_df=data,scored_df=data.copy(),item_cols=list(data)[1:],id_col="ID",group_col=None,
                    is_dichotomous=False,nav_page="MTK: RSM",rsm_lr=False,rsm_person_method="MAP").items():app.session_state[k]=v
    app.run();app.button(key="rsm_run").click().run()
    assert not app.exception,app.exception
    assert len(calls)==1
    assert not app.session_state["_repro_history"].errors
    cache=app.session_state["rsm_request"]["conditional_person_cache"]
    table=next(v["table"]for k,v in cache.items()if k[0]=="MAP")
    assert table.Birey.tolist()==data.ID.tolist()
    assert table.iloc[-1]["Gözlenen madde"]==0 and pd.isna(table.iloc[-1]["Yetenek (θ)"])
    assert table.iloc[0]["Gözlenen madde"]==7
    app.radio(key="rsm_person_method").set_value("EAPsum").run()
    assert not app.exception and len(calls)==1
    assert "rsm_csv_persons"not in{d.key for d in app.get("download_button")}
    assert any("EAPsum"in error.value for error in app.error)

def test_docx_renderer_warning_does_not_change_captured_content_cache(monkeypatch):
    """Rendering limitation is retained without a new fit or duplicate rendering."""
    from copy import deepcopy
    from types import SimpleNamespace
    import plotly.graph_objects as go
    import ui.academic_word as word
    import reports.academic_docx as docx
    session={};built=[];png_calls=[]
    current={"tables":{"Persons":[{"theta":.25}]},"warnings":[],"provenance":{}}
    monkeypatch.setattr(word.st,"session_state",session)
    monkeypatch.setattr(word.st,"markdown",lambda *a,**k:None)
    monkeypatch.setattr(word.st,"download_button",lambda *a,**k:None)
    monkeypatch.setattr(word,"adapt_screen",lambda *a,**k:deepcopy(current))
    monkeypatch.setattr(word,"convergence",lambda rec:True)
    original_png=word._plotly_png
    def png(*args):
        png_calls.append(1);return original_png(*args)
    monkeypatch.setattr(word,"_plotly_png",png)
    def build(result,**kwargs):
        built.append(deepcopy(result));return ("DOCX-"+str(len(built))).encode()
    monkeypatch.setattr(docx,"build_academic_docx",build)
    recorder=SimpleNamespace(calls=[{"module":"core.irt_rsm","function":"fit"}],imported={},errors=[])
    page="MTK: RSM"
    def render(data="same-data"):
        word.CTX.set(dict(page=page,source=None,data_key=data,widgets={},view_widgets={},
            tables=[],metrics={},notes=[],figures=[],plotly=[("Wright",go.Figure(go.Histogram(y=[1,2,3])))],existing=[]))
        word.finish(recorder)
        return session["_academic_history"][page]
    first=render()
    assert first["result"]["warnings"] and "statik biçime"in first["result"]["warnings"][0]
    assert first["cache_input"]["warnings"]==[]
    assert render()["docx"]is first["docx"] and len(built)==len(png_calls)==1
    assert render()["result"]["warnings"]==first["result"]["warnings"]
    current["tables"]["Persons"][0]["theta"]=.5
    assert render()["docx"]is not first["docx"] and len(built)==len(png_calls)==2
    assert render("changed-data")["docx"]is not first["docx"] and len(built)==3
    monkeypatch.setattr(word.st,"session_state",{})
    # A new session cannot reuse the first session's cached bytes.
    fresh_session=word.st.session_state
    word.CTX.set(dict(page=page,source=None,data_key="same-data",widgets={},view_widgets={},
        tables=[],metrics={},notes=[],figures=[],plotly=[],existing=[]))
    word.finish(recorder)
    assert fresh_session["_academic_history"][page]["docx"]is not first["docx"]
