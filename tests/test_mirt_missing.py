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
        if str(p).endswith("mirt_missing/EVIDENCE.json"):raise FileNotFoundError
        return original(p,*a,**k)
    monkeypatch.setattr(Path,"read_text",absent)
    with pytest.raises(ValueError,match="kanıtı"):require_verified("2PL")
