"""Observed-response preparation/reporting for verified native MIRT families.

No imputation or estimator. Complete inputs continue through the original path.
Missing-profile comparisons are numerical only; no historical certificate extends.
"""
import numpy as np
import pandas as pd

SUPPORTED=frozenset(("Rasch","1PL (a=1)","2PL","GRM","PCM","GPCM","NRM"))
def prepare(data,model,labels=None):
    data=pd.DataFrame(data)
    if model not in SUPPORTED:raise ValueError("Bu modelin eksik-yanıt yolu doğrulanmadı")
    absent=data.isna()
    if absent.all(axis=0).any():raise ValueError("Tamamen eksik madde kestirilemez")
    informative=~absent.all(axis=1)
    if informative.sum()<30:raise ValueError("En az 30 yanıt veren katılımcı gerekli")
    if model=="NRM":
        labels=tuple(str(v).strip().upper() for v in (labels if labels is not None else ("A","B","C","D","E")))
        if not 3<=len(labels)<=20 or len(set(labels))!=len(labels):raise ValueError("Nominal etiketler benzersiz, kategori sayısı 3–20 olmalı")
        mapping={v:i for i,v in enumerate(labels)}
        def encode(v):
            if pd.isna(v):return -1
            key=str(v).strip().upper()
            if key not in mapping:raise ValueError("Tanımsız nominal yanıt: "+key)
            return mapping[key]
        x=data.map(encode).astype(int)
    else:
        x=data.apply(pd.to_numeric,errors="raise")
        values=x.to_numpy(dtype=float,na_value=np.nan);observed=values[~absent.to_numpy()]
        if not np.isfinite(observed).all() or not np.array_equal(observed,np.floor(observed)):raise ValueError("Gözlenen yanıtlar sonlu tamsayı olmalı")
        if model in ("Rasch","1PL (a=1)","2PL"):
            if not np.isin(observed,[0,1]).all():raise ValueError("Gözlenen ikili yanıtlar 0/1 olmalı")
            labels=("0","1")
        else:
            origin=int(observed.min());maximum=int(observed.max())
            if origin not in (0,1) or not 3<=maximum-origin+1<=20:raise ValueError("Sıralı kategoriler 0/1'den başlamalı; kategori sayısı 3–20 olmalı")
            labels=tuple(str(i) for i in range(origin,maximum+1));x=x-origin
        x=x.mask(absent,-1).astype(int)
    expected=set(range(len(labels)))
    if any(set(x.loc[x[c]>=0,c])!=expected for c in x):raise ValueError("Her maddede tüm tanımlı gözlenen kategoriler bulunmalı; eksik kategori uydurulmaz")
    if not np.array_equal(x.to_numpy()<0,absent.to_numpy()):raise ValueError("Eksik yanıt maskesi değişti")
    return x,tuple(labels),dict(original=data.copy(deep=True),mask=absent.copy(),informative=informative.to_numpy())

def add_report(outcome,metadata,frames,ids):
    missing=outcome.get("missing")
    if missing is None:return
    x=outcome["coded"];counts=(x>=0).sum(axis=1).to_numpy();empty=counts==0
    metadata.update(Missing_cells=int(missing["mask"].to_numpy().sum()),Informative_persons=int((~empty).sum()),
                    Fully_missing_persons=int(empty.sum()),Missing_likelihood="Observed responses only; ignorable missingness assumption, not empirically established",
                    Missing_scope="LIMITED / fixed-parameter native-R checks; calibrated independent missing-data comparison only for registered M2PL fixture")
    frames["Missingness"]=pd.DataFrame(dict(ID=ids,Observed_responses=counts,Score_status=np.where(empty,"Yanıt yok — kişi puanı sunulmaz","Gözlenen yanıtlara koşullu")))
    raw=missing["original"]
    frames["Responses"]=pd.DataFrame([dict(ID=ids[n],Item=str(item),Response=raw.iloc[n,j],Observed=bool(not missing["mask"].iloc[n,j])) for n in range(len(x)) for j,item in enumerate(x.columns)])
    metadata["Limitations"]=str(metadata.get("Limitations",""))+" Eksikler atanmaz; tamamen yanıtsız kişiler kestirime katkı vermez ve kişi puanları sunulmaz. Eksikliğin göz ardı edilebilirliği varsayımdır."
def withhold_prior_only(rows,coded):
    counts=(coded>=0).sum(axis=1).to_numpy();empty=counts==0
    cols=[c for c in rows if str(c).startswith("F") or str(c).startswith("Posterior_SD_")]
    rows.loc[empty,cols]=np.nan
    rows["Yanıtlanan madde"]=counts
    rows["Puan durumu"]=np.where(empty,"Yanıt yok — puan sunulmaz","Gözlenen yanıtlara koşullu")
    return rows

def require_verified(model,exploratory=False):
    """Fail closed until the exact family has archived executed numerical evidence."""
    import json
    from pathlib import Path
    try:
        evidence=json.loads((Path(__file__).resolve().parents[1]/"validation/mirt_missing/EVIDENCE.json").read_text())
        report=evidence["report"]
        family="Rasch" if model=="1PL (a=1)" else model
        fixed=any(r["family"]==family and bool(r["exploratory"])==bool(exploratory) and r["status"].startswith("PASS") for r in report["fixed"])
        calibrated=report.get("calibration") or {}
        if not fixed or calibrated.get("status")!="PASS":raise ValueError("Bağımsız eksik-yanıt doğrulaması bu profil için tamamlanmadı")
    except (OSError,KeyError,TypeError,json.JSONDecodeError) as exc:
        raise ValueError("Bağımsız eksik-yanıt kanıtı bulunamadı; analiz kapalı") from exc
