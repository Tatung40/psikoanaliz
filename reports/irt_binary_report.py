"""Binary IRT (Rasch, 1PL–4PL) figures and report bundle from Python mirt results only.

Restores the scientific output types of the removed B13 report on the library route: ICC, IIC, TIF,
SEM, theta distribution, person–item (Wright) map, parameter distribution, asymptotes, 300 dpi PNGs,
item-parameter SE/Wald CI and an Excel/ZIP bundle. Every number comes from the fitted Python mirt
report (curves, information, parameters) and the person EAP table; nothing is re-estimated.
"""
import io
import zipfile

import numpy as np
import pandas as pd

KINDS = ("ICC", "IIC", "TIF", "SEM", "Theta dağılımı", "Wright haritası", "Parametre dağılımı", "Asimptotlar")
FREE = {"Rasch": "b", "1PL": "b", "2PL": "ab", "3PL": "abc", "4PL": "abcd"}


def kinds(model,global_fit=False):
    base=KINDS if model in ("3PL", "4PL") else KINDS[:-1]
    return base+(("Korelasyon artıkları",) if global_fit else ())


def _theta(persons):
    column = next(c for c in persons.columns if c in ("Yetenek (θ)", "θ"))
    theta = np.asarray(persons[column], float)
    return theta[np.isfinite(theta)]


def person_method(persons):
    if persons is not None and len(persons) and "Yöntem" in persons:
        return str(persons["Yöntem"].iloc[0]).split()[0]
    return "EAP"


def descriptive_map_itemfit(outcome, responses):
    """Keep computed statistics but withhold inference for the new item-MAP profiles."""
    if outcome.model not in ("1PL","2PL") or outcome.estimation!="MAP":
        raise ValueError("Bu kapı yalnız yeni 1PL/2PL MAP profilleri içindir.")
    from core.irt_library_diagnostics import library_itemfit
    frame=library_itemfit(outcome.fit,responses,model=outcome.model)
    for name in ("p_value","p_value_adjusted"):
        if name in frame:frame[name]=np.nan
    frame["Bilimsel durum"]="DESCRIPTIVE / NOT CERTIFIED"
    frame["Not"]="Bu MAP profilinde çıkarımsal madde uyumu doğrulanmadığından p değeri gösterilmez."
    return frame


def png_bytes(report, persons, kind, selected=None):
    """Deterministic 300 dpi PNG of one chart; raises for a chart the model does not define."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    model = report.model
    if kind not in kinds(model,global_fit=bool(getattr(report,'global_fit',None))):
        raise ValueError(f"{kind} bu model için tanımlı değil.")
    items = report.parameters
    names = items["Madde"].astype(str).tolist()
    info = report.information
    fig = Figure(figsize=(9, 5.5), layout="constrained")
    ax = fig.add_subplot(111)
    if kind=="Korelasyon artıkları":
        residual=report.global_fit["residuals"]
        values=residual.to_numpy(float)
        limit=max(float(np.max(np.abs(values))),1e-12)  # correlations may differ by up to2; never clip at1
        image=ax.imshow(values,cmap="RdBu_r",vmin=-limit,vmax=limit)
        fig.colorbar(image,ax=ax,label="Gözlenen − model korelasyonu (betimsel)")
        ax.set_xticks(range(len(residual)),labels=residual.columns,rotation=90)
        ax.set_yticks(range(len(residual)),labels=residual.index)
    elif kind in ("ICC", "IIC"):
        chosen = list(selected or names[:8])
        if set(chosen) - set(names):
            raise ValueError("Bilinmeyen madde.")
        for name in chosen:
            if kind == "ICC":
                curve = report.curves[(report.curves.Madde == name) & (report.curves.Kategori == "1")]
                ax.plot(curve["Theta"], curve["Olasılık"], label=name)
            else:
                ax.plot(info["θ"], info[f"I_{name}"], label=name)
        ax.legend(fontsize=7, ncol=2)
        ax.set_xlabel("Theta")
        ax.set_ylabel("P(X=1 | θ)" if kind == "ICC" else "Madde bilgisi")
    elif kind == "TIF":
        ax.plot(info["θ"], info["Test bilgisi"]); ax.set_xlabel("Theta"); ax.set_ylabel("Test bilgisi")
    elif kind == "SEM":
        ax.plot(info["θ"], info["SEM(θ)"]); ax.set_xlabel("Theta"); ax.set_ylabel("SEM(θ) = 1/√I(θ)")
    elif kind == "Theta dağılımı":
        ax.hist(_theta(persons), bins=30); ax.set_xlabel(f"θ ({person_method(persons)})"); ax.set_ylabel("Kişi sayısı")
    elif kind == "Wright haritası":
        ax.hist(_theta(persons), bins=30, orientation="horizontal", color="#4C78A8")
        ax.set_xlabel("Kişi sayısı"); ax.set_ylabel(f"θ ({person_method(persons)}) ve madde b")
        for i, (name, b) in enumerate(zip(names, items["b"])):
            ax.annotate(name, xy=(0, float(b)), xytext=(-8 - (i % 3) * 10, 0),
                        textcoords="offset points", fontsize=6, ha="right")
            ax.axhline(float(b), color="#E45756", lw=.4, alpha=.6)
    elif kind == "Parametre dağılımı":
        free = FREE[model]
        ax.boxplot([np.asarray(items[p], float) for p in free])
        ax.set_xticks(range(1, len(free) + 1), list(free))
    else:
        ax.bar(names, items["c"], label="c (alt asimptot)")
        if model == "4PL":
            ax.scatter(names, items["d"], color="#E45756", label="d (üst asimptot)")
        ax.set_ylim(0, 1); ax.legend(); ax.tick_params(axis="x", rotation=90)
    ax.set_title(f"{model} — {kind} (Python mirt)")
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=300)
    return stream.getvalue()


def method_text(report, inference_reason, persons=None, itemfit=None):
    meta = report.metadata
    map_fit = meta.get("Kestirim") == "MAP"
    uncertainty = ("Parametre SH: Oakes ters log-posterior eğriliği; MAP örnekleme SH/GA sertifikası değildir.\n" if map_fit else
                   "Parametre SH: kütüphane Oakes gözlenen bilgisi; sınırdaki parametrelerde Wald GA yok.\n")
    fit_note = "LogLik/AIC/BIC MAP noktasındadır; klasik ML model seçimi değildir.\n" if map_fit else ""
    selected=person_method(persons)
    terms={"EAP":"yanıt örüntüsüne koşullu posterior SS",
           "MAP":"ters log-posterior eğriliği; posterior SS veya örnekleme SH değil",
           "MLE":"gözlenen maddelerin beklenen Fisher bilgisine koşullu SH",
           "WLE":"gözlenen maddelerin beklenen Fisher bilgisine koşullu SH; ağırlıklı amaç eğriliği değil",
           "EAPsum":"toplam puana koşullu posterior SS"}
    person_note=(f"Birey yöntemi: {selected}. Belirsizlik: {terms.get(selected,'tablodaki yöntem tanımı')}.\n"
                 "Madde kalibrasyonu belirsizliği dahil değildir; bu yöntem karşılaştırması GA kapsaması sertifikası değildir.\n")
    if (persons is not None and "Posterior %95 alt" in persons.columns and "Bağımsızlık koşulu" in persons.columns
            and persons["Bilimsel durum"].astype(str).str.contains("SCOPED CERTIFIED").all()):
        person_note=("Bağımsız kişi aralıkları: referans N3000/J12 MAP/GH61 N(0,1) tasarımında bağımsız 300 kalibrasyonla SCOPED CERTIFIED.\n"
                     "Posterior %95 aralık eşit kuyruklu Bayesçidir; sabit θ ve uç bölgelerde %95 sıklıkçı kapsama sağlamaz.\n"
                     "Skor GA: madde kestirimlerine koşullu tam Poisson-binomial test terslemesi; doğrulama θ=-4..4 (21 nokta) ve N(0,1) kuyruk ortalamalarıyla sınırlıdır.\n"
                     "±inf sonuçlar tanımlanabilirlik sınırlılığıdır; boş güven kümesinde sınırlar verilmez. J30 ve farklı DGP doğrulanmadı.\n")
    p3_note=""
    if itemfit is not None and "S-X² kısıtlı referans p" in itemfit:
        p3_note=("S-X²: istatistik değişmez; yeni p sütunu kısıtlı Gauss MAP referansıdır (B4095, ayrı 1024 eğitim çekilişi). "
                 "Klasik χ² p değeri NOT CERTIFIED olarak kapalıdır. Karar madde düzeyindedir; FWER/FDR sertifikası değildir.\n"
                 "Doğrulama yalnız kayıtlı N3000/J12/3PL MAP/GH61/default-prior/N(0,1) tasarımıdır; kullanıcı tasarımı doğrulanmadı. "
                 "Kabul toleransı 24 model-madde eşzamanlı Tip-I üst sınırı ≤.07; tam nominal .05 kontrolü iddia edilmez. Seed tablolardadır.\n")
    if itemfit is not None and "4PL Q kısıtlı referans p" in itemfit:
        p3_note+=("4PL Q: ayrı kovaryans-standartlaştırılmış artık istatistiği; S-X² veya olağan χ² p değeri değildir. "
                  "Kısıtlı Gauss MAP referansı B4095, bağımsız1024 eğitim çekilişi; yalnız kayıtlı N3000/J12/default MAP/GH61 tasarımı. "
                  "Nonmonotonluk ve yerel bağımlılık duyarlılığı kapsamda; iki aşamalı şekil gücü doğrulanmadı. "
                  "Kullanıcı DGP’si, FWER/FDR ve tam nominal .05 kontrolü sertifikalanmaz.\n")
    return ("PsikoAnaliz — İkili MTK rapor paketi\n"
            f"Model: {report.model}\nMotor: Python mirt 1.2.0 (tek kestirim altyapısı)\n"
            f"N: {meta.get('N')} | Madde: {meta.get('Madde')} | Yakınsama: {meta.get('Yakınsama')}\n"
            f"Madde kestirimi: {meta.get('Kestirim')}\n"
            f"Önsel profili: {meta.get('Madde önseli','mevcut yöntem profili')}\n"
            "Ölçek: θ ~ N(0,1); P = c + (d − c)·logistic(a(θ − b))\n"
            f"Kişi puanları: {selected}; bilgi SEM(θ) = 1/√I_test(θ) ayrı bir çıktıdır.\n"
            ) + uncertainty + fit_note + person_note + p3_note + (f"SH durumu: {inference_reason}\n" if inference_reason else "") + (
            "Wright haritası (2PL–4PL): b her modelde aynı θ ölçeğindedir; yalnız 1PL/2PL'de P = .5 noktasıdır.\n")

def bundle(report, persons, inference, inference_reason, itemfit=None, onestep=None, score_sets=None):
    """(xlsx bytes, zip bytes) with every table, the method text and all applicable 300 dpi PNGs."""
    from reports.irt_b14_report import safe_frame
    tables = {"Model_Ozeti": pd.DataFrame([report.metadata]), "Madde_Parametreleri": report.parameters,
              "Kisi_Yetenekleri": persons, "Bilgi_SEM": report.information}
    if getattr(report,"global_fit",None):
        tables["Global_Uyum"]=report.global_fit["table"]
        tables["Global_Korelasyon_Artiklari"]=report.global_fit["residuals"].rename_axis("Madde").reset_index()
        if "comparisons" in report.global_fit:
            tables["ML_LRT_Karsilastirmalari"]=report.global_fit["comparisons"]
    if score_sets is not None:
        tables["4PL_CD_Skor_Guven_Kumeleri"]=score_sets
    if inference is not None:
        tables["Parametre_SH_GA"] = inference
    if itemfit is not None and not itemfit.empty:
        tables["Madde_Uyumu"] = itemfit
    if onestep is not None:
        tables["Parametre_GA_TekAdim"] = onestep
    tables = {k: v for k, v in tables.items() if v is not None}  # retain P4-C1 bundles without person rows
    xlsx = io.BytesIO()
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        for name, frame in tables.items():
            safe_frame(frame).to_excel(writer, sheet_name=name[:31], index=False)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{report.model}_rapor.xlsx", xlsx.getvalue())
        z.writestr(f"{report.model}_yontem.txt", method_text(report, inference_reason, persons, itemfit)+
                   "\nKüresel uyum: tam ilk/ikinci moment kovaryansı, serbest/bağlı Jacobian, etkin rank. "+
                   "MAP RMSEA2/CFI/TLI betimseldir; M2 χ² ve RMSEA GA sertifikası değildir. "+
                   "Ayrı QLI varsa M2 yerine konulmaz. C(α) kümeleri ayrı frekansçı skor ters çevirmedir; Wald GA değildir.\n")
        for name, frame in tables.items():
            z.writestr(f"tablolar/{name}.csv", safe_frame(frame).to_csv(index=False))
        for kind in kinds(report.model,global_fit=bool(getattr(report,"global_fit",None))):
            z.writestr(f"grafikler/{kind}.png", png_bytes(report, persons, kind))
    return xlsx.getvalue(), archive.getvalue()
