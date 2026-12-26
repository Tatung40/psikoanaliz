"""B14 descriptive reporting; no unsupported IRT inference is invented."""
import io
import json
import zipfile
import numpy as np
import pandas as pd

def _safe(v):
    if isinstance(v,str) and v.lstrip().lstrip('\ufeff').lstrip().startswith(("=","+","-","@")):
        return "'"+v
    return v

def safe_frame(frame):
    from reports.itemfit_presentation import itemfit_frame
    return spreadsheet_frame(itemfit_frame(frame))

def spreadsheet_frame(frame):
    # Escape presentation copies only. A response named Infit is still a response.
    out=frame.copy()
    for col in out:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col]=out[col].map(_safe)
    out.columns=[_safe(str(c)) for c in out.columns]
    return out

def category_frequencies(coded,labels):
    rows=[]
    n=len(coded)
    for col in coded:
        counts=coded[col].value_counts()
        for index,label in enumerate(labels):
            count=int(counts.get(index,0))
            rows.append({"Madde":str(col),"Kategori":str(label),
                         "Kod":index,"Frekans":count,"Yüzde":100*count/n})
    return pd.DataFrame(rows)

def quality_report(coded,labels,model):
    rows=[]
    n=len(coded)
    for col in coded:
        counts=coded[col].value_counts()
        proportions=np.array([counts.get(i,0)/n for i in range(len(labels))],float)
        rows.append({"Madde":str(col),"Farklı kategori":int((proportions>0).sum()),
            "En seyrek kategori (n)":int(counts.min()) if len(counts) else 0,
            "En yaygın kategori (%)":float(proportions.max()*100),
            "Düşük frekans (<5)":int(sum(counts.get(i,0)<5 for i in range(len(labels)))),
            "Uyarı":"Kategori seyrekliği" if min(counts.get(i,0) for i in range(len(labels)))<5 else "—"})
    return pd.DataFrame(rows)

def summary_metadata(result):
    raw=result["result"]
    vals={"Model":result["model"],"Motor":result["engine"],
          "Bilimsel durum":result["status"],"N":result["N"],"Madde sayısı":result["k"],
          "Kategori sayısı":len(result["labels"]),"Etiketler":", ".join(result["labels"])}
    for name,attr in (("Yakınsama","converged"),("logLik","log_likelihood"),
                      ("Parametre sayısı","n_parameters"),("Yineleme","n_iterations")):
        try:
            value=getattr(raw,attr)
            if isinstance(value,(str,int,float,bool,np.integer,np.floating,np.bool_)):
                vals[name]=value
        except Exception:
            continue
    return pd.DataFrame([{"Özellik":k,"Değer":v} for k,v in vals.items()])

def report_tables(result,extras=None):
    from reports.irt_b14_audit import interpretation_audit
    frames={"Bilimsel Denetim":interpretation_audit(result)["table"],"Meta":summary_metadata(result),
        "Kategori Frekansları":category_frequencies(result["coded"],result["labels"]),
        "Kalite Denetimi":quality_report(result["coded"],result["labels"],result["model"])}
    try:
        from core.irt_python_mirt_parameters import coef_with_se_table
        p=coef_with_se_table(result["result"])
        if not isinstance(p,pd.DataFrame):p=pd.DataFrame(p)
        frames["Motor Parametreleri"]=p.reset_index()
    except Exception as exc:
        frames["Parametre Açıklaması"]=pd.DataFrame([{"Açıklama":"Motor parametre tablosu mevcut değil.",
                                                       "Gerekçe":str(exc)}])
    try:
        from core.irt_b14_persons_info import person_scores, information_table
        frames["Kişi Yetenekleri"]=(extras or {})["Kişi Yetenekleri"] if "Kişi Yetenekleri" in (extras or {}) else person_scores(result)
        frames["Bilgi Fonksiyonları"]=information_table(result)
    except Exception as exc:
        frames["Kişi ve Bilgi Açıklaması"]=pd.DataFrame([{"Açıklama":"Kişi/bilgi tablosu üretilemedi.","Gerekçe":str(exc)}])
    # Optional sections computed on screen for this same fit (diagnostics, model comparison).
    for name,frame in (extras or {}).items():
        frames[name]=pd.DataFrame(frame)
    return frames

def export_xlsx(frames):
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine="openpyxl") as writer:
        for name,frame in frames.items():
            safe_frame(frame).to_excel(writer,sheet_name=name[:31],index=False)
    return buf.getvalue()

def export_zip(result,extras=None):
    from reports.irt_b14_narrative import guided_report
    frames=report_tables(result,extras)
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("B14_rapor.xlsx",export_xlsx(frames))
        z.writestr("B14_Aciklamali_Rapor.md",guided_report(result).encode("utf-8"))
        for name,frame in frames.items():
            slug={"Bilimsel Denetim":"bilimsel_denetim","Meta":"meta","Kategori Frekansları":"kategori_frekans",
                  "Kalite Denetimi":"kalite","Motor Parametreleri":"parametre",
                  "Parametre Açıklaması":"aciklama","Kişi Yetenekleri":"kisi_yetenekleri",
                  "Bilgi Fonksiyonları":"bilgi_fonksiyonlari","Kişi ve Bilgi Açıklaması":"kisi_bilgi_aciklama",
                  "Model Karşılaştırması":"model_karsilastirma","Tanı Durumu":"tani_durumu"}.get(name)
            slug=slug or "tani_"+"".join(ch if ch.isalnum() else "_" for ch in name.removeprefix("Tanı - ").lower())
            z.writestr(slug+".csv",safe_frame(frame).to_csv(index=False).encode("utf-8-sig"))
        z.writestr("BILIMSEL_UYARI.txt",
            "B14 deneysel Python mirt kestirimi. SH, GA, model uyumu, yerel bagimsizlik "
            "ve parametre esitligi bagimsiz referansla dogrulanmamistir. "
            "NRM secenek kodlari nominaldir; yanlis/dogru ya da basari sirasi degildir.\n")
    return buf.getvalue()
