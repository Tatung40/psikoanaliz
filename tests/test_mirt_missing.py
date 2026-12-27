"""Deterministic mask and export contracts; no calibration or R execution."""
import io
import numpy as np
import pandas as pd
import pytest
from core.irt_mirt_missing import prepare,add_report,withhold_prior_only

def fixture(categories=2,nominal=False):
    a=np.resize(np.arange(categories),(40,6)).astype(float)
    # Every column must contain every category.
    a=(np.arange(40)[:,None]+np.arange(6)[None,:])%categories
    d=pd.DataFrame(a,columns=list("ABCDEF"))
    if nominal:d=d.map(lambda v:"ABCD"[v])
    else:d=d.astype(float)
    d.iloc[0,:]=np.nan;d.iloc[1,0]=np.nan
    return d

@pytest.mark.parametrize("model,C",[("Rasch",2),("1PL (a=1)",2),("2PL",2),("GRM",4),("PCM",4),("GPCM",4),("NRM",4)])
def test_missing_mask_categories_and_order(model,C):
    d=fixture(C,model=="NRM")
    if model in ("GRM","PCM","GPCM"):d=d+1
    x,labels,m=prepare(d,model,tuple("ABCD") if model=="NRM" else None)
    np.testing.assert_array_equal(x.to_numpy()<0,d.isna().to_numpy())
    assert len(x)==40 and list(x.index)==list(d.index)
    assert m["informative"].sum()==39
    assert len(labels)==C and all(set(x.loc[x[c]>=0,c])==set(range(C)) for c in x)
    pd.testing.assert_frame_equal(m["original"],d)

def test_prior_only_suppression_and_machine_readable_exports():
    d=fixture();x,_,m=prepare(d,"2PL")
    rows=pd.DataFrame(dict(ID=np.arange(40),F1=np.ones(40),F2=np.ones(40),Posterior_SD_1=np.ones(40),Posterior_SD_2=np.ones(40)))
    rows=withhold_prior_only(rows,x)
    assert rows.loc[0,["F1","F2","Posterior_SD_1","Posterior_SD_2"]].isna().all()
    assert rows.loc[1,"F1"]==1 and rows.loc[1,"Yanıtlanan madde"]==5
    meta={};frames={}
    add_report(dict(coded=x,missing=m),meta,frames,np.arange(40))
    assert meta["Missing_cells"]==7 and meta["Fully_missing_persons"]==1
    r=frames["Responses"]
    assert len(r)==240 and (~r.Observed).sum()==7
    assert r.loc[~r.Observed,"Response"].isna().all()
    csv=pd.read_csv(io.StringIO(r.to_csv(index=False)))
    assert csv.Response.isna().sum()==7
    stream=io.BytesIO()
    with pd.ExcelWriter(stream,engine="xlsxwriter") as w:
        for key,value in frames.items():value.to_excel(w,sheet_name=key,index=False)
    assert pd.read_excel(io.BytesIO(stream.getvalue()),sheet_name="Responses").Response.isna().sum()==7

def test_invalid_missing_structures_fail_closed():
    d=fixture();d["A"]=np.nan
    with pytest.raises(ValueError,match="Tamamen eksik"):prepare(d,"2PL")
    d=fixture(4,True);d.iloc[2,2]="UNKNOWN"
    with pytest.raises(ValueError,match="Tanımsız"):prepare(d,"NRM",tuple("ABCD"))
    with pytest.raises(ValueError,match="doğrulanmadı"):prepare(fixture(),"Bifactor")

def test_complete_inputs_are_unchanged_in_preparation():
    d=fixture().iloc[2:].copy()
    x,_,m=prepare(d,"2PL")
    np.testing.assert_array_equal(x,d)
    assert not m["mask"].to_numpy().any()

def test_no_prior_only_covariance_or_historical_scope_promotion():
    from pathlib import Path
    source=Path("core/irt_multidim.py").read_text()
    assert "if data.isna().any().any():" in source
    assert "fit_x=x if missing is None else x.loc[missing['informative']].replace(-1,np.nan)" in source
    assert "withhold_prior_only" in source

def test_unarchived_profiles_are_refused(monkeypatch):
    from core.irt_mirt_missing import require_verified
    from pathlib import Path
    original=Path.read_text
    def absent(p,*a,**k):
        if p.as_posix().endswith("mirt_missing/EVIDENCE.json"):raise FileNotFoundError
        return original(p,*a,**k)
    monkeypatch.setattr(Path,"read_text",absent)
    with pytest.raises(ValueError,match="kanıtı"):require_verified("2PL")


def test_archived_missing_ui_upload_results_xlsx_zip_docx_without_recalibration(monkeypatch):
    """Production UI/preparation/export contract replay of an archived R fit.
    The native API receives the real observed rows; its cache returns the saved
    reference result. This is a software test, never new calibration evidence.
    """
    import json,zipfile
    from pathlib import Path
    from functools import wraps
    import mirt
    from mirt.results.fit_result import FitResult
    from docx import Document
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    import ui.irt_multidim_view as view
    from validation.mirt_stage1 import compare as H
    root=Path(__file__).resolve().parents[1]
    evidence=json.loads((root/"validation/mirt_missing/EVIDENCE.json").read_text())
    files=evidence["files"];cal=evidence["report"]["calibration"];cfg=cal["settings"]
    assert cal["status"]=="PASS" and cal["Python_converged"] and cal["R"]["converged"]
    data=pd.read_csv(io.StringIO(files["M2PL_MCAR/data.csv"]),na_values=["NA"])
    pars=pd.read_csv(io.StringIO(files["M2PL_MCAR/fit/parameters.csv"]))
    meta=cal["R"]
    cached=FitResult.from_dict(dict(model=dict(name="MIRT",n_items=cfg["k"],n_factors=2,
        item_names=list(data),n_categories=None,loading_pattern=cfg["pattern"]),
        parameters=dict(slopes=pars[["a1","a2"]].to_numpy().tolist(),intercepts=pars.d.tolist()),
        log_likelihood=meta["logLik"],aic=meta["AIC"],bic=meta["BIC"],n_observations=len(data),
        n_parameters=21,n_iterations=meta["iterations"],converged=meta["converged"],
        latent_covariance=meta["covariance"],latent_mean=[0.,0.]))
    observed=pd.concat([pd.DataFrame([[np.nan]*len(data.columns)],columns=data.columns),data],ignore_index=True)
    ids=["FULLY-MISSING"]+[f"ID-{len(data)-i:04d}" for i in range(len(data))]
    uploaded=observed.copy();uploaded.insert(0,"PersonID",ids)
    raw=io.BytesIO(uploaded.to_csv(index=False).encode());raw.name="actual_missing.csv"
    uploader=st.file_uploader;uploads=[];fits=[]
    @wraps(uploader)
    def upload(*a,**k):
        if k.get("key")=="md_file":uploads.append(1);return raw
        return uploader(*a,**k)
    monkeypatch.setattr(st,"file_uploader",upload)
    original=mirt.fit_mirt
    @wraps(original)
    def saved_fit(x,*a,**k):
        pd.testing.assert_frame_equal(pd.DataFrame(x).reset_index(drop=True),data.reset_index(drop=True))
        fits.append(1);return cached
    monkeypatch.setattr(mirt,"fit_mirt",saved_fit)
    # Any accidental real EM is forbidden: this test reuses the existing fit only.
    def no_estimation(*a,**k):raise AssertionError("No recalibration authorized")
    monkeypatch.setattr(mirt.EMEstimator,"fit",no_estimation)
    page="Çok Boyutlu MTK (MIRT)"
    at=AppTest.from_file(str(root/"app.py"),default_timeout=240)
    for k,v in dict(raw_df=uploaded.copy(),scored_df=None,item_cols=list(data),id_col="PersonID",nav_page=page).items():
        at.session_state[k]=v
    at.run();assert not at.exception
    at.selectbox(key="md_profile").select("2PL_2D").run();assert not at.exception
    at.button(key="md_run").click().run();assert not at.exception
    assert uploads and len(fits)==1
    saved=at.session_state[view.KEY];outcome=saved["outcome"];result=saved["result"]
    np.testing.assert_array_equal(outcome["coded"].to_numpy()<0,observed.isna().to_numpy())
    assert result["metadata"]["Missing_cells"]==int(observed.isna().sum().sum())
    assert result["metadata"]["Fully_missing_persons"]==1
    assert result["metadata"]["Item_parameter_CI"]==result["metadata"]["Item_parameter_SE"]=="WITHHELD"
    for method in ("EAP","MAP"):
        t=result["tables"][method]
        assert t.ID.tolist()==ids and t.loc[0,["F1","F2"]].isna().all()
        assert np.isfinite(t.loc[1:,["F1","F2"]]).all().all()
    covariance=result["tables"]["PosteriorCovariance"]
    assert covariance.loc[covariance.ID==ids[0],"Covariance"].isna().all()
    assert np.isfinite(covariance.loc[covariance.ID!=ids[0],"Covariance"]).all()
    # The archived R scores were computed on the declared fixed grid, so they belong to the fixed-grid table.
    eap=result["tables"]["EAP_fixed_grid"];reference=pd.read_csv(io.StringIO(files["M2PL_MCAR/fit/eap.csv"]))
    np.testing.assert_allclose(eap.loc[1:,["F1","F2"]],reference[["F1","F2"]],atol=.001,rtol=0)
    book=pd.read_excel(io.BytesIO(saved["bundle"]["xlsx"]),sheet_name=None)
    assert book["EAP"].ID.tolist()==ids and book["EAP"].loc[0,["F1","F2"]].isna().all()
    assert book["Responses"].Response.isna().sum()==int(observed.isna().sum().sum())
    assert book["Responses"].groupby("ID",sort=False).size().index.tolist()==ids
    with zipfile.ZipFile(io.BytesIO(saved["bundle"]["zip"])) as z:
        zrows=pd.read_csv(z.open("Responses.csv"))
        assert zrows.Response.isna().sum()==int(observed.isna().sum().sum())
        assert pd.read_csv(z.open("EAP.csv")).loc[0,["F1","F2"]].isna().all()
    payload=at.session_state["_academic_history"][page]["docx"]
    word=Document(io.BytesIO(payload))
    text="\n".join([p.text for p in word.paragraphs]+[c.text for t in word.tables for r in t.rows for c in r.cells])
    assert word.tables and "FULLY-MISSING" in text
    assert "Yanıt yok" in text or "puan sunulmaz" in text
    prior_envelope=at.session_state["_academic_history"][page]["result"]
    at.run();assert not at.exception and len(fits)==1
    next_envelope=at.session_state["_academic_history"][page]["result"]
    assert at.session_state["_academic_history"][page]["docx"] is payload, json.dumps({k:[prior_envelope[k],next_envelope[k]] for k in prior_envelope if prior_envelope[k]!=next_envelope[k]},ensure_ascii=False,default=str)
    # Same-shape change of the uploaded bytes must invalidate the previous report.
    changed=uploaded.copy();row,col=np.argwhere(observed.notna().to_numpy())[0]
    changed.iloc[row,col+1]=1-changed.iloc[row,col+1]
    raw.seek(0);raw.truncate(0);raw.write(changed.to_csv(index=False).encode())
    at.run();assert not at.exception and view.KEY not in at.session_state


@pytest.mark.parametrize("family,free_c,free_u",[("3PL",False,False),("3PL",True,False),("4PL",False,False),("4PL",True,True)])
def test_scipy_asymptote_missing_responses_still_refused_before_optimization(monkeypatch,family,free_c,free_u):
    from core import irt_multidim_general as general
    def forbidden(*a,**k):raise AssertionError("Missing responses reached SciPy optimizer")
    monkeypatch.setattr(general,"minimize",forbidden)
    pattern=np.array([[1,0]]*3+[[0,1]]*3)
    spec=general.Specification(pattern,family=family,free_c=free_c,free_u=free_u,u=.95)
    with pytest.raises(ValueError,match="Complete binary data"):
        general.fit(fixture(),spec,n_quadpts=5)

@pytest.mark.parametrize("family",["3PL","4PL","RSM"])
def test_unsupported_native_missing_family_remains_refused(family):
    from core.irt_multidim import fit
    with pytest.raises(ValueError,match="Desteklenmeyen MIRT ailesi"):
        fit(fixture(),family,[[1,0]]*3+[[0,1]]*3,n_quadpts=5)

@pytest.mark.parametrize("family",["Rasch","PCM","NRM"])
def test_unverified_missing_exploratory_configuration_remains_refused(family):
    from core.irt_multidim import fit
    d=fixture(2 if family=="Rasch" else 4,family=="NRM")
    with pytest.raises(ValueError,match="keşfedici profil doğrulanmadı"):
        fit(d,family,[[1,0]]*3+[[0,1]]*3,exploratory=True,n_quadpts=5)

def test_missing_bifactor_still_requires_complete_data():
    from core.irt_multidim import fit
    d=pd.DataFrame((np.arange(40)[:,None]+np.arange(9)[None,:])%2,dtype=float)
    d.iloc[0,0]=np.nan
    with pytest.raises(ValueError,match="eksiksiz"):
        fit(d,"Bifactor",np.repeat(np.arange(3),3),n_quadpts=5)

@pytest.mark.parametrize("value",[2.,np.inf,-np.inf,.5])
def test_invalid_observed_binary_value_is_not_missing(value):
    d=fixture();d.iloc[2,2]=value
    with pytest.raises(ValueError):prepare(d,"2PL")
