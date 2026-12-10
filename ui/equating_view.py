"""Test Eşitleme ve Bağlantılama — KTK eşitleme, MTK bağlantılama ve MTK puan eşitleme ekranları.

Only R-referenced, scientifically compatible combinations are offered (validation/equating/CERTIFICATION.md).
Results are cached per session by a hash of every result-affecting input; nothing is shared across sessions.
"""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from core.reproducible import recorded

from core import equating_ctt as C
from core import equating_irt as I
from core import equating_kernel as KE
from core.equating_scope import CTT_SCOPE, IRT_SCOPE, WITHHELD, scope_label

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "validation/equating/fixtures"
KEY = "_equating_results"
DESIGNS = {"Eşdeğer gruplar (EG)": "EG", "Tek grup (SG)": "SG", "Dengelenmiş tek grup (CB)": "CB", "Ortak test ile denk olmayan gruplar (NEAT)": "NEAT"}
TYPES_TR = {"mean": "Ortalama", "linear": "Doğrusal", "equipercentile": "Eşit yüzdelikli", "circle-arc": "Dairesel yay", "kernel": "Çekirdek (kernel)"}
METHODS_TR = {"tucker": "Tucker", "levine": "Levine (gözlenen puan)", "levine true": "Levine (gerçek puan)",
              "braun/holland": "Braun–Holland", "frequency estimation": "Frekans kestirimi",
              "chained": "Zincirleme", "nominal weights": "Nominal ağırlıklar",
              "NEAT_PSE": "Çekirdek: art-tabakalama (PSE)", "NEAT_CE": "Çekirdek: zincirleme (CE)"}
KERNELS_TR = {"gaussian": "Gauss", "logistic": "Lojistik", "uniform": "Tekdüze (uniform)"}
SIM_TR = {"mean-mean": "Çoklu Ortalama/Ortalama (IPF)", "mean-gmean": "Çoklu Ortalama/Geometrik ortalama",
          "irf": "Çoklu madde tepki fonksiyonu (IRF)", "trf": "Çoklu test tepki fonksiyonu (TRF)"}
FAMILIES = {"İki kategorili 3PL": ("dich", "3PL"), "İki kategorili 2PL": ("dich", "2PL"),
            "İki kategorili 1PL/Rasch (A=1)": ("dich", "1PL"), "GRM": ("poly", "GRM"), "GPCM": ("poly", "GPCM"),
            "PCM (A=1)": ("poly", "PCM"), "Karma format (3PL + GPCM)": ("mixed", "MIXED"),
            "NRM (yalnız Haebara bağlantılama)": ("nrm", "NRM")}
LINK_TR = {"mean/mean": "Ortalama/Ortalama", "mean/sigma": "Ortalama/Sigma", "mean/gmean": "Ortalama/Geometrik ortalama",
           "haebara": "Haebara", "stocking-lord": "Stocking–Lord", "mean (A=1)": "Ortalama kaydırma (A=1)",
           "haebara (A=1)": "Haebara (A=1)", "stocking-lord (A=1)": "Stocking–Lord (A=1)"}
THETA = np.linspace(-4, 4, 41)
WEIGHTS = np.exp(-THETA ** 2 / 2) / np.exp(-THETA ** 2 / 2).sum()
NOTE = "SEE ve güven aralıkları yalnız sonuçta belirtilen yöntem, popülasyon ve örnekleme koşullarında geçerlidir."


def _hash(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p.to_csv(index=False).encode() if isinstance(p, pd.DataFrame) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _cached(page, key, compute):
    """Session-local, one result per page; recomputed only when an input hash changes. Failures are never cached."""
    from core.reproducible import _ACTIVE, displayed
    store = st.session_state.get(KEY, {})
    if store.get(page, {}).get("key") != key:
        store.pop(page, None)
        recorder = _ACTIVE.get();start = len(recorder.keep) if recorder is not None else 0
        error_start = len(recorder.errors) if recorder is not None else 0
        result = compute()  # raises on refusal: nothing is stored
        produced = list(recorder.keep[start:]) if recorder is not None else []
        store = st.session_state.setdefault(KEY, {})
        store[page] = dict(key=key, result=result, bundle=None, producers=produced, producer_recorder=recorder,
                           recording_errors=list(recorder.errors[error_start:]) if recorder is not None else [])
    else:
        # Cached result shown on a rerun/navigation: link the recorded producer outputs again (no recomputation), so
        # the Akademik Word and script lifecycle survive exactly as for other cached pages.
        current = _ACTIVE.get(); source = store[page].get("producer_recorder")
        previous_others = current.others if current is not None else ()
        try:
            if current is not None and source is not None and source is not current:
                current.others = current.others + (source,)
            displayed(*store[page].get("producers", ()))
            if current is not None and source is None:
                current.errors.append("Cached calculation has no original producer recording; faithful replay is unavailable.")
            if current is not None:
                current.errors.extend(e for e in store[page].get("recording_errors", ()) if e not in current.errors)
        finally:
            if current is not None:
                current.others = previous_others
    return store[page]


def _source(label, example, help_text, key):
    up = st.file_uploader(label, type=["csv"], key=key, help=help_text)
    if up is not None:
        return pd.read_csv(up), up.name
    st.caption(f"Dosya yüklenmezse örnek veri kullanılır: `{example}` (indirip şablon olarak kullanabilirsiniz).")
    df = pd.read_csv(FIX / example)
    st.download_button("Örnek/şablon CSV indir", df.to_csv(index=False).encode(), example, "text/csv", key=key + "_tpl")
    return df, example


def _figure(kind, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    if kind == "equating":
        for name, tab in result["tables"].items():
            if "y_eşdeğeri" in tab:
                ax.plot(tab["x_puanı"], tab["y_eşdeğeri"], marker="o", ms=3, label=name)
                for se_column in ("SEE (analitik, EG)", "SEE (kernel, analitik EG)", "SEE (bootstrap, 64)", "SEE (kernel, analitik SG/NEAT)"):
                    if se_column in tab:
                        ax.errorbar(tab["x_puanı"], tab["y_eşdeğeri"], yerr=tab[se_column],
                                    fmt="none", capsize=2, elinewidth=.6, label=name + (" (±1 bootstrap SEE)" if "bootstrap" in se_column else " (±1 analitik SEE)"))
                if "z_eşdeğeri" in tab:
                    ax.plot(tab["x_puanı"], tab["z_eşdeğeri"], marker="s", ms=3, label=name + " (Z)")
        lo, hi = ax.get_xlim(); ax.plot([lo, hi], [lo, hi], "k--", lw=.8, label="Özdeşlik")
        ax.set_xlabel("X form puanı"); ax.set_ylabel("Y ölçeğinde eşdeğer puan")
    elif kind == "network":
        tab = result["tables"]["Bağlantılama ağı"]
        ax.bar(range(len(tab)), tab["A"], color="#164877"); ax.set_xticks(range(len(tab))); ax.set_xticklabels(tab["Bağlantı"] if "Bağlantı" in tab else tab["Dönüşüm"], rotation=45, ha="right", fontsize=7)
        ax.axhline(1, color="k", lw=.8, ls="--"); ax.set_ylabel("A (eğim sabiti)")
    else:
        tab = result["tables"]["Test karakteristik eğrileri"]
        for col in [c for c in tab if c != "theta"]:
            ax.plot(tab["theta"], tab[col], label=col)
        ax.set_xlabel("θ (Y ölçeği)"); ax.set_ylabel("Beklenen test puanı")
    ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130); plt.close(fig)
    return buf.getvalue()


def _docx(title, result, png):
    from docx import Document
    from docx.shared import Inches
    doc = Document(); doc.add_heading(title, 1)
    for k, v in result["meta"].items():
        doc.add_paragraph(f"{k}: {v}")
    doc.add_paragraph(NOTE)
    for w in result["warnings"]:
        doc.add_paragraph("Uyarı: " + w)
    for name, tab in result["tables"].items():
        doc.add_heading(name, 2)
        t = tab.head(80)
        table = doc.add_table(rows=1, cols=len(t.columns)); table.style = "Table Grid"
        for c, col in zip(table.rows[0].cells, t.columns):
            c.text = str(col)
        for row in t.itertuples(index=False):
            cells = table.add_row().cells
            for c, v in zip(cells, row):
                c.text = f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)
    if png:
        doc.add_picture(io.BytesIO(png), width=Inches(5.5))
    out = io.BytesIO(); doc.save(out)
    return out.getvalue()


def _exports(page, title, entry, kind):
    if entry["bundle"] is None:  # built once per result; reruns reuse the same bytes
        r = entry["result"]; png = _figure(kind, r)
        meta = dict(r["meta"], Uyarılar=r["warnings"], WITHHELD=WITHHELD, Not=NOTE)
        csv = "\n\n".join(f"# {n}\n" + t.to_csv(index=False) for n, t in r["tables"].items()).encode()
        xbuf = io.BytesIO()
        with pd.ExcelWriter(xbuf, engine="openpyxl") as w:
            pd.DataFrame([(k, json.dumps(v, ensure_ascii=False, default=str) if not isinstance(v, str) else v) for k, v in meta.items()],
                         columns=["Alan", "Değer"]).to_excel(w, sheet_name="Kapsam", index=False)
            for n, t in r["tables"].items():
                t.to_excel(w, sheet_name=n[:31], index=False)
        docx = _docx(title, r, png)
        manifest = json.dumps(dict(page=page, input_sha256=entry["key"], **meta), ensure_ascii=False, indent=1, default=str).encode()
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("sonuclar.csv", csv); z.writestr("sonuclar.xlsx", xbuf.getvalue()); z.writestr("akademik_rapor.docx", docx)
            z.writestr("grafik.png", png); z.writestr("manifest.json", manifest)
            if r.get("raw_bootstrap") is not None:z.writestr("bootstrap_frekanslari.json", json.dumps(r["raw_bootstrap"],ensure_ascii=False,default=lambda v:v.tolist() if hasattr(v,"tolist") else str(v)))
        entry["bundle"] = dict(csv=csv, xlsx=xbuf.getvalue(), docx=docx, png=png, manifest=manifest, zip=zbuf.getvalue())
    b = entry["bundle"]
    st.image(b["png"], use_container_width=True)
    cols = st.columns(3)
    for i, (ext, mime) in enumerate([("csv", "text/csv"), ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                                     ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
                                     ("png", "image/png"), ("manifest", "application/json"), ("zip", "application/zip")]):
        name = "manifest.json" if ext == "manifest" else f"esitleme.{ext}"
        cols[i % 3].download_button(ext.upper(), b[ext], name, mime, key=f"eq_dl_{page}_{ext}", use_container_width=True)


def _show(result):
    from ui.presentation import UNCERTIFIED_LABEL, short_status
    status = short_status(result["meta"]["Bilimsel durum"])   # full status stays in the exports and manifest
    if status:
        st.caption(UNCERTIFIED_LABEL)
    for w in result["warnings"]:
        st.warning(w)
    for name, tab in result["tables"].items():
        st.markdown(f"**{name}**")
        st.dataframe(tab, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ KTK eşitleme
def kernel_compute(df, design, method, kernel, kx, ky, kv):
    if design == "EG":
        if not {"form", "score"} <= set(df.columns):
            raise ValueError("EG verisi 'form' (X/Y) ve 'score' sütunları gerektirir")
        fx, fy = C.freq(df.score[df.form == "X"], kx), C.freq(df.score[df.form == "Y"], ky)
        r = KE.kernel_equate("EG", kernel=kernel, r=fx / fx.sum(), s=fy / fy.sum(), N=fx.sum(), M=fy.sum())
    elif design == "SG":
        if not {"x", "y"} <= set(df.columns):
            raise ValueError("SG verisi aynı kişilere ait 'x' ve 'y' sütunları gerektirir")
        P = C.bifreq(df.x, df.y, kx, ky); r = KE.kernel_equate("SG", kernel=kernel, P=P / P.sum(), N=len(df))
    elif design == "CB":
        if not {"group", "x", "y"} <= set(df.columns):
            raise ValueError("CB verisi 'group' (1: X sonra Y, 2: Y sonra X), 'x' ve 'y' sütunları gerektirir")
        g1, g2 = df[df.group.astype(str) == "1"], df[df.group.astype(str) == "2"]
        A, B = C.bifreq(g1.x, g1.y, kx, ky), C.bifreq(g2.x, g2.y, kx, ky)
        r = KE.kernel_equate("CB", kernel=kernel, P12=A / A.sum(), P21=B / B.sum(), N=len(g1), M=len(g2))
    else:
        if not {"group", "total", "anchor"} <= set(df.columns):
            raise ValueError("NEAT verisi 'group' (P/Q), 'total' ve 'anchor' sütunları gerektirir")
        P, Q = df[df.group == "P"], df[df.group == "Q"]
        A, B = C.bifreq(P.total, P.anchor, kx, kv), C.bifreq(Q.total, Q.anchor, ky, kv)
        r = KE.kernel_equate(method, kernel=kernel, P=A / A.sum(), Q=B / B.sum(), N=len(P), M=len(Q))
    des = method if design == "NEAT" else design
    lbl = scope_label("kernel", des, kernel)
    htab = pd.DataFrame([dict(Bant=k, h=v) for k, v in r["h"].items()])
    tab = pd.DataFrame({"x_puanı": np.arange(len(r["eqYx"])), "y_eşdeğeri": r["eqYx"]})
    warnings = ["Çekirdek eşitlemede güven aralığı kapsaması doğrulanmadı; GA gösterilmez."]
    if design == "EG":
        from core.equating_kernel_uncertainty import kernel_eg_see
        try:
            tab["SEE (kernel, analitik EG)"] = kernel_eg_see(fx, fy, kernel=kernel, equating=r)
        except ValueError as exc:
            warnings.append(f"Analitik kernel SEE raporlanmadı: {exc}")
        warnings.append("SEE seçilen bant genişliğine koşulludur; bant seçimi belirsizliğini içermez.")
    elif kernel=="gaussian" and (design=="SG" or (design=="NEAT"and method=="NEAT_CE")):
        from core.equating_shared_uncertainty import joint_kernel_see
        try:
            countsP,countsQ=(P,None) if design=="SG" else(A,B)
            se=joint_kernel_see(des,countsP,countsQ,equating=r,kernel=kernel)
            tab["SEE (kernel, analitik SG/NEAT)"]=se["SEE"]
            warnings.append("SEE bant genişliğine koşulludur; GA kapsaması doğrulanmadı.")
        except ValueError as exc:warnings.append(f"Analitik SEE raporlanmadı: {exc}")
    else:
        warnings.append("Bu desende çekirdek SEE henüz doğrulanmadı; gösterilmez.")
    if "SEE (kernel, analitik SG/NEAT)" in tab:lbl=lbl.replace("SEE WITHHELD","SEE LIMITED / kayıtlı pozitif ortak frekans profili")
    return dict(meta={"Desen": des, "Tür": TYPES_TR["kernel"], "Çekirdek": KERNELS_TR[kernel], "Yöntem": METHODS_TR.get(method, "—"),
                      "Bant genişliği seçimi": "PEN1 (KPEN=0), Brent; kequate 1.6.4 kuralları", "Bilimsel durum": lbl},
                tables={"Puan dönüşüm tablosu": tab, "Bant genişlikleri": htab}, warnings=warnings)


def ctt_compute(df, design, type_, method, w1, degree, kx, ky, kv, internal=True, kernel=None, ci_profile=None, independent_population=False, frequency_profile=False, frequency_population=False, frequency_seed=None, conditional_eg=False):
    if type_ == "kernel":
        return kernel_compute(df, design, method, kernel or "gaussian", kx, ky, kv)
    warnings = []
    qualified_frequency=None
    if frequency_profile:
        if not(design=="SG"and type_ in("linear","equipercentile")and degree is None and kx==ky==7 and ci_profile is None):
            raise ValueError("Kayıtlı frekans GA yalnız ön düzgünleştirmesiz SG/0–7 puan kapsamındadır.")
        if not {"x", "y"} <= set(df.columns):
            raise ValueError("SG verisi aynı kişilere ait 'x' ve 'y' sütunları gerektirir")
        from core.frequency_qualified_intervals import compute
        qualified_frequency=compute(C.bifreq(df.x,df.y,kx,ky),type_,declared=frequency_population,seed=frequency_seed)
    if ci_profile is not None and not(design=="EG"and type_=="linear"and degree is None):
        raise ValueError("GA seçimi yalnız ön düzgünleştirmesiz bağımsız EG doğrusal yönteminde geçerli.")
    if design == "EG":
        if not {"form", "score"} <= set(df.columns):
            raise ValueError("EG verisi 'form' (X/Y) ve 'score' sütunları gerektirir")
        fx, fy = C.freq(df.score[df.form == "X"], kx), C.freq(df.score[df.form == "Y"], ky)
        if type_ == "mean" and kx != ky:
            warnings.append("Farklı puan aralıkları: ortalama eşitlemede eğim puan aralıkları oranıdır (R equate genel doğrusal kuralı).")
        r = C.equate_groups(fx, fy, type_, degree)
    elif design == "CB":
        if not {"group", "x", "y"} <= set(df.columns):
            raise ValueError("CB verisi 'group' (1: X sonra Y, 2: Y sonra X), 'x' ve 'y' sütunları gerektirir")
        g1, g2 = df[df.group.astype(str) == "1"], df[df.group.astype(str) == "2"]
        r = C.counterbalanced(C.bifreq(g1.x, g1.y, kx, ky), C.bifreq(g2.x, g2.y, kx, ky), type_)
        warnings.append("CB: iki sıralamanın momentleri eşit ağırlıkla birleştirilir; sıralama etkisi varsayımı kullanıcıya aittir.")
    elif design == "SG":
        if not {"x", "y"} <= set(df.columns):
            raise ValueError("SG verisi aynı kişilere ait 'x' ve 'y' sütunları gerektirir")
        r = qualified_frequency["equating"] if qualified_frequency is not None else C.single_group(C.bifreq(df.x, df.y, kx, ky), type_, degree)
    else:
        if not {"group", "total", "anchor"} <= set(df.columns):
            raise ValueError("NEAT verisi 'group' (P/Q), 'total' ve 'anchor' sütunları gerektirir")
        P, Q = df[df.group == "P"], df[df.group == "Q"]
        r = C.neat(C.bifreq(P.total, P.anchor, kx, kv), C.bifreq(Q.total, Q.anchor, ky, kv), type_,
                   "levine" if method == "levine true" else method, w1=w1, lts=method == "levine true", internal=internal)
        warnings.append("NEAT: ortak test her iki grupta aynı yapıyı ölçmeli; yöntem varsayımları (ör. Tucker/Levine) farklıdır.")
    if degree:
        warnings.append("Loglinear ön düzgünleştirme: R equate ile sayısal fark glm yakınsama toleransı düzeyindedir (bkz. kapsam).")
    lbl = scope_label("ctt", design, type_, method, degree)
    tab = pd.DataFrame({"x_puanı": r["scale"], "y_eşdeğeri": r["yx"]})
    boot=None
    if degree is None and ((design=="SG"and type_ in("linear","equipercentile"))or(design=="EG"and type_=="equipercentile")):
        from core.equating_shared_uncertainty import bootstrap_frequency_see
        try:
            boot=qualified_frequency["bootstrap"] if qualified_frequency is not None else bootstrap_frequency_see(design,type_,xy=C.bifreq(df.x,df.y,kx,ky))if design=="SG"else bootstrap_frequency_see(design,type_,fx=fx,fy=fy)
            tab["SEE (bootstrap, 64)"]=boot["SEE"]
            warnings.append("Bootstrap SEE64 tekrara koşulludur; GA kapsaması doğrulanmadı.")
        except ValueError as exc:warnings.append(f"Bootstrap SEE raporlanmadı: {exc}")
    if design == "EG" and type_ == "linear" and degree is None:
        from core.equating_uncertainty import eg_linear_see
        try:
            tab["SEE (analitik, EG)"] = eg_linear_see(fx, fy)
        except ValueError as exc:
            warnings.append(f"Analitik SEE raporlanmadı: {exc}")
        warnings.append("SEE bağımsız eşdeğer gruplar için analitiktir; güven aralığı kapsaması doğrulanmadığından GA raporlanmaz.")
    if not any(str(column).startswith("SEE (") for column in tab.columns):
        warnings.append("Bu eşitleme profilinde SEE ve güven aralıkları doğrulanmadı; raporlanmaz (WITHHELD).")
    meta={"Desen": design, "Tür": TYPES_TR[type_], "Yöntem": METHODS_TR.get(method, "—"),"Sentetik ağırlık (P)": r.get("w1", "—"), "Bilimsel durum": lbl}
    if conditional_eg is True:
        if design!="EG" or type_!="linear" or degree is not None or ci_profile is not None:
            raise ValueError("Conditional EG linear intervals require independent groups, no smoothing and no population-certified interval selection.")
        se=np.asarray(tab.get("SEE (analitik, EG)",[]),float)
        point=tab["y_eşdeğeri"].to_numpy(float)
        if se.shape!=point.shape or not np.isfinite(se).all() or np.any(se<0) or not np.isfinite(point).all():
            raise ValueError("Matched analytical EG SEE unavailable.")
        note="Pointwise asymptotic 95% Wald intervals conditional on independent identically distributed sampling within equivalent populations, finite nonzero score variances and the unsmoothed linear delta-method SEE. Finite-sample coverage and simultaneous bands unverified."
        tab["%95 GA alt"]=point-1.96*se;tab["%95 GA üst"]=point+1.96*se
        tab["Method"]=note
        meta["Conditional_interval"]=note
        warnings=[w for w in warnings if w!="SEE bağımsız eşdeğer gruplar için analitiktir; güven aralığı kapsaması doğrulanmadığından GA raporlanmaz."]
        warnings.append(note)
    if ci_profile is not None:
        from core.equating_intervals import intervals
        ci=intervals(fx,fy,ci_profile,independent_population=independent_population)
        tab["%95 GA alt"]=ci["lower"];tab["%95 GA üst"]=ci["upper"];meta.update(ci["metadata"])
        warnings=[w for w in warnings if w!="SEE bağımsız eşdeğer gruplar için analitiktir; güven aralığı kapsaması doğrulanmadığından GA raporlanmaz."]
        warnings.append(ci["metadata"]["GA_uyarı"]);warnings.append(ci["metadata"]["GA_kapsamı"])
    if qualified_frequency is not None:
        tab["%95 GA alt"]=qualified_frequency["lower"];tab["%95 GA üst"]=qualified_frequency["upper"]
        meta.update(qualified_frequency["metadata"])
        warnings=[w for w in warnings if w!="Bootstrap SEE64 tekrara koşulludur; GA kapsaması doğrulanmadı."]
        warnings.append(qualified_frequency["metadata"]["GA_uyarı"])
    if boot is not None:meta.update(SEE_durumu="AVAILABLE WITH LIMITED EVIDENCE",SEE_yöntemi=boot["uncertainty"],Bootstrap_seed=boot["seed"],Bootstrap_tekrar=boot["reps"],Bootstrap_frekans_sha256=boot["draw_sha256"],Bootstrap_RNG=boot["RNG"])
    return dict(meta=meta,tables={"Puan dönüşüm tablosu": tab},warnings=warnings,raw_bootstrap=boot)


def render_ctt():
    page = "Test Eşitleme: KTK"
    st.subheader("🔄 KTK Test Eşitleme")
    design = DESIGNS[st.selectbox("Veri toplama deseni", list(DESIGNS), key="eq_ctt_design")]
    example = {"EG": "ctt_eg.csv", "SG": "ctt_sg.csv", "CB": "ctt_cb.csv", "NEAT": "ctt_neat.csv"}[design]
    df, src = _source("Puan verisi (CSV)", example, "EG: form,score · SG: x,y · CB: group(1/2),x,y · NEAT: group,total,anchor", f"eq_ctt_up_{design}")
    types = (["mean", "linear"] if design == "CB" else list(C.TYPES)) + ["kernel"]
    type_ = st.selectbox("Eşitleme türü", types, index=min(2, len(types) - 1), format_func=TYPES_TR.get, key=f"eq_ctt_type_{design}")
    method, w1, degree, internal, kernel = None, None, None, True, None
    if type_ == "kernel":
        kernel = st.selectbox("Çekirdek", list(KERNELS_TR), format_func=KERNELS_TR.get, key="eq_ctt_kernel")
        if design == "NEAT":
            method = st.selectbox("NEAT çekirdek yöntemi", ["NEAT_PSE", "NEAT_CE"], format_func=METHODS_TR.get, key="eq_ctt_kmethod")
    elif design == "NEAT":
        opts = list(C.NEAT_SUPPORT[type_]) + (["levine true"] if type_ == "linear" else [])
        method = st.selectbox("NEAT yöntemi", opts, format_func=METHODS_TR.get, key=f"eq_ctt_method_{type_}")
        w1 = st.slider("Sentetik popülasyon ağırlığı (P grubu)", 0., 1., .5, .05, key="eq_ctt_w1")
        internal = st.checkbox("Ortak test toplam puana dahil (iç çapa)", value=True, key="eq_ctt_internal")
    elif type_ == "equipercentile" and st.checkbox("Loglinear ön düzgünleştirme", key="eq_ctt_smooth"):
        degree = int(st.number_input("Loglinear derece", 1, 6, 3, key="eq_ctt_degree"))
    c1, c2, c3 = st.columns(3)
    def num(col, sel=None):
        if col not in df:
            return 0
        v = pd.to_numeric(df[col] if sel is None else df.loc[sel, col], errors="coerce")
        return int(v.max()) if v.notna().any() else 0
    xmax = num("score", df.form == "X") if design == "EG" and "form" in df else num("x") if design in ("SG", "CB") else num("total", df.group == "P") if "group" in df else 0
    ymax = num("score", df.form == "Y") if design == "EG" and "form" in df else num("y") if design in ("SG", "CB") else num("total", df.group == "Q") if "group" in df else 0
    st.caption("Puan aralığı test uzunluğuna göre bildirilmelidir; varsayılan gözlenen en yüksek puandır.")
    kx = int(c1.number_input("X en yüksek puan", 1, 500, max(xmax, 1), key=f"eq_ctt_kx_{design}"))
    ky = int(c2.number_input("Y en yüksek puan", 1, 500, max(ymax, 1), key=f"eq_ctt_ky_{design}"))
    kv = int(c3.number_input("Ortak test en yüksek puan", 1, 500, max(num("anchor"), 1), key="eq_ctt_kv")) if design == "NEAT" else None
    ci_profile=None;independent_population=False
    if design=="EG"and type_=="linear"and degree is None:
        from core.equating_intervals import PROFILES,population
        ci_profile=st.selectbox("Noktasal %95 GA için beyan edilen popülasyon", [None,*PROFILES],format_func=lambda v:"GA kapalı"if v is None else PROFILES[v],key="eq_ctt_ci_profile")
        if ci_profile is not None:
            st.dataframe(population(ci_profile),hide_index=True)
            independent_population=st.checkbox("Gruplar bağımsız; gerçek popülasyon puan dağılımları bu tablodakilerle aynıdır.",key="eq_ctt_ci_assumptions")
            st.warning("Bu varsayımlar örneklemden doğrulanamaz. GA yalnız eşit N300/1000 ve gösterilen popülasyonlarda doğrulandı.")
    conditional_eg=False
    if design=="EG" and type_=="linear" and degree is None and ci_profile is None:
        conditional_eg=st.checkbox("Koşullu asimptotik GA: gruplar bağımsız, grup içi örnekleme i.i.d. ve popülasyonlar eşdeğer; sonlu örneklem kapsaması doğrulanmadı.",key="eq_conditional_eg")
    frequency_profile=False;frequency_population=False;frequency_seed=None
    if design=="SG"and type_ in("linear","equipercentile")and degree is None and kx==ky==7:
        from core.frequency_qualified_intervals import population
        data_key=_hash(df,kx,ky)
        if st.session_state.get("_eq_frequency_data")!=data_key:
            import secrets
            st.session_state["_eq_frequency_data"]=data_key
            st.session_state["eq_frequency_population"]=False
            st.session_state["_eq_frequency_seed"]=secrets.randbits(128)
        frequency_profile=st.checkbox("Kayıtlı ortak popülasyon için noktasal %95 GA",key="eq_frequency_profile")
        if frequency_profile:
            st.dataframe(population(),use_container_width=True)
            frequency_population=st.checkbox("Kişi çiftleri bağımsız örneklendi; gerçek ortak popülasyon dağılımı gösterilen tabloyla aynıdır.",key="eq_frequency_population")
            st.warning("Varsayımlar örneklemden doğrulanamaz. Doğrusal GA N300/1000; eşit yüzdelikli GA yalnız N1000 için doğrulandı.")
            frequency_seed=st.session_state["_eq_frequency_seed"]
    if st.button("Eşitlemeyi çalıştır", key="eq_ctt_run", type="primary"):
        st.session_state["eq_ctt_requested"] = True
    if not st.session_state.get("eq_ctt_requested"):
        return
    args = (design, type_, method, w1, degree, kx, ky, kv, internal, kernel,ci_profile,independent_population,frequency_profile,frequency_population,frequency_seed,conditional_eg)
    try:
        from core.equating_shared_uncertainty import _fingerprint
        from core.equating_intervals import fingerprint as ci_fingerprint
        from core.frequency_qualified_intervals import fingerprint as frequency_fingerprint
        entry = _cached(page, _hash(df, args + ("master-scope-v1",_fingerprint(),ci_fingerprint(),frequency_fingerprint())), lambda: ctt_compute(df, *args))
    except (ValueError, RuntimeError) as e:
        st.error(f"Analiz reddedildi: {e}"); return
    _show(entry["result"]); _exports(page, "KTK Test Eşitleme Raporu", entry, "equating")


# ------------------------------------------------------------------ MTK
def _item(model, p, item_id):
    """Item parameters enter the analysis through the public constructor, recorded like any producer call so that
    link/tcc/equate calls on them are faithfully replayable (no reimplementation; values unchanged)."""
    from core.reproducible import public_call
    return public_call("core.equating_irt", "Item", model, np.asarray(p, float), item_id)


def _to_base(item, A, B):
    """Recorded public Item.to_base (same computation) so transformed items stay replayable."""
    from core.reproducible import public_call
    return public_call("core.equating_irt", "Item.to_base", item, A, B)


def _forms(df, family):
    kind, model = FAMILIES[family]
    need = {"form", "item"}
    if not need <= set(df.columns):
        raise ValueError("Parametre tablosu 'form' ve 'item' sütunları gerektirir")
    def build(z, m):
        items = []
        for _, r in z.iterrows():
            if m in ("3PL", "2PL", "1PL"):
                a = 1. if m == "1PL" else float(r.a); c = float(r.c) if m == "3PL" and "c" in r and pd.notna(r.c) else 0.
                items.append(_item("drm", [a, float(r.b), c], str(r["item"])))
            else:
                k = int(r.ncat); p = [1. if m == "PCM" else float(r.a)] + [float(r[f"b{j+1}"]) for j in range(k - 1)]
                items.append(_item("grm" if m == "GRM" else "gpcm", p, str(r["item"])))
        return items
    if kind == "dich":
        return {f: build(df[df.form == f], model) for f in ("X", "Y")}
    if kind == "nrm":
        def nrm(z):
            ac = sorted(c for c in z.columns if c[0] == "a" and c[1:].isdigit()); cc = sorted(c for c in z.columns if c[0] == "c" and c[1:].isdigit())
            return [_item("nrm", [float(r[c]) for c in ac] + [float(r[c]) for c in cc], str(r["item"])) for _, r in z.iterrows()]
        return {f: nrm(df[df.form == f]) for f in ("X", "Y")}
    if kind == "poly":
        if "model" in df:
            df = df[df.model == model]
        return {f: build(df[df.form == f], model) for f in ("X", "Y")}
    raise ValueError("Karma format örnek dosyası için iki tablo gerekir")


def _mixed_forms(dich, poly):
    d = {f: [_item(i.model, i.p, "D:" + i.id) for i in _forms(dich, "İki kategorili 3PL")[f]] for f in ("X", "Y")}
    g = {f: [_item(i.model, i.p, "G:" + i.id) for i in _forms(poly, "GPCM")[f]] for f in ("X", "Y")}
    return {f: d[f] + g[f] for f in ("X", "Y")}


def irt_compute(forms, family, equate, method, w1, symmetric):
    rasch = FAMILIES[family][1] in ("1PL", "PCM")
    if FAMILIES[family][0] == "nrm":
        if equate:
            raise ValueError("NRM için puan eşitleme reddedilir (sıralı olmayan kategoriler)")
        method = "haebara"
    ax, ay = I.anchors(forms["X"], forms["Y"])
    links = I.link(forms["X"], forms["Y"], THETA, WEIGHTS, symmetric=symmetric, rasch=rasch)
    ltab = pd.DataFrame([dict(Yöntem=LINK_TR[m], A=v["A"], B=v["B"], Durum=scope_label("link", family, m, symmetric))
                         for m, v in links.items()])
    anchor = pd.DataFrame(dict(Çapa=[i.id for i in ax], Model=[i.model for i in ax], Kategori=[i.ncat for i in ax]))
    warnings = [] if not rasch else ["Rasch/1PL/PCM: model tanımı gereği eğimler 1'de tutulur; A=1, yalnız B kestirilir."]
    if FAMILIES[family][0] == "nrm":
        warnings.append("NRM: yalnız Haebara; R eşdeğerliği plink'in belgelenmiş act.nrm örneğindedir. Az çapalı sentetik veride plink negatif/dejenere A üretti; sonuçları dikkatle yorumlayın.")
    chosen = method if method in links else ("mean (A=1)" if rasch else method)
    A, B = links[chosen]["A"], links[chosen]["B"]
    X = [_to_base(i, A, B) for i in forms["X"]]
    tables = {"Bağlantılama sabitleri": ltab, "Çapa maddeleri": anchor,
              "Test karakteristik eğrileri": pd.DataFrame(dict(theta=THETA, **{"X (önce)": I.tcc(forms["X"], THETA), "X (Y ölçeğinde)": I.tcc(X, THETA), "Y": I.tcc(forms["Y"], THETA)}))
              if FAMILIES[family][0] != "nrm" else pd.DataFrame(dict(theta=THETA, **{f"X {i.id} kategori olasılığı (Y ölçeğinde) k={k}": i.probs(THETA)[:, k] for i in X[:1] for k in range(i.ncat)})),
              "Dönüştürülmüş X parametreleri": pd.DataFrame([dict(Madde=i.id, Model=i.model, **{f"p{j}": v for j, v in enumerate(i.p)}) for i in X])}
    meta = {"Model ailesi": family, "Bağlantılama yöntemi": LINK_TR[chosen], "A": A, "B": B,
            "Ölçüt": "simetrik (Q1+Q2)" if symmetric else "temel ölçek (Q1)", "D": 1.7,
            "Bilimsel durum": scope_label("link", family, chosen, symmetric)}
    if equate:
        t = I.true_score(X, forms["Y"]); o = I.observed_score(X, forms["Y"], (THETA, WEIGHTS), (THETA, WEIGHTS), w1=w1)
        tables["Gerçek puan eşitleme"] = pd.DataFrame({"x_puanı": t["score"], "theta": t["theta"], "y_eşdeğeri": t["y_equivalent"]})
        tables["Gözlenen puan eşitleme"] = pd.DataFrame({"x_puanı": o["score"], "y_eşdeğeri": o["y_equivalent"], "f(x)": o["fx"],
                                                          "g(y) [aynı uzunluk varsa]": o["gy"][:len(o["fx"])] if len(o["gy"]) >= len(o["fx"]) else np.nan})
        warnings.append("Gözlenen puan eşitlemede en düşük puanın dönüşümü Kolen–Brennan sürekleştirmesini izler; R plink bu uç noktayı 0'a sabitler.")
        meta["Bilimsel durum"] = scope_label("equate", family, chosen, symmetric)
        meta["Sentetik ağırlık"] = w1
    return dict(meta=meta, tables=tables, warnings=warnings)


def poly_chain_compute(df, family):
    model = FAMILIES[family][1]
    if not {"form", "item", "ncat", "a"} <= set(df.columns):
        raise ValueError("Parametre tablosu 'form', 'item', 'ncat', 'a', 'b1..' sütunları gerektirir")
    if "model" in df:
        df = df[df.model == model]
    names = sorted(df.form.astype(str).unique())
    if names != ["X", "Y", "Z"]:
        raise ValueError("Zincir puan eşitleme üç form gerektirir: X (temel), Y, Z; zincir X–Y–Z ortak maddelerle bağlanmalı")
    m = model.lower()
    forms = {f: [_item(m, [float(r.a)] + [float(r[f"b{j+1}"]) for j in range(int(r.ncat) - 1)], str(r["item"])) for _, r in df[df.form == f].iterrows()]
             for f in names}
    yx = I.link(forms["Y"], forms["X"], THETA, WEIGHTS)["stocking-lord"]
    zy = I.link(forms["Z"], forms["Y"], THETA, WEIGHTS)["stocking-lord"]
    zx = I.compose(zy, yx)
    on_x = dict(X=forms["X"], Y=[_to_base(i, yx["A"], yx["B"]) for i in forms["Y"]], Z=[_to_base(i, zx["A"], zx["B"]) for i in forms["Z"]])
    tse = {f: I.true_score(on_x["X"], on_x[f]) for f in "YZ"}
    ose = {f: I.observed_score(on_x["X"], on_x[f], (THETA, WEIGHTS), (THETA, WEIGHTS), w1=.5) for f in "YZ"}
    const = pd.DataFrame([dict(Bağlantı="Y→X (doğrudan)", A=yx["A"], B=yx["B"]), dict(Bağlantı="Z→Y (doğrudan)", A=zy["A"], B=zy["B"]),
                          dict(Bağlantı="Z→Y→X (zincir bileşimi)", A=zx["A"], B=zx["B"])])
    cats = pd.DataFrame([dict(Form=f, Madde=len(forms[f]), En_yüksek_puan=sum(i.ncat - 1 for i in forms[f])) for f in names])
    lbl = scope_label("chain", family)
    return dict(meta={"Model ailesi": family, "Bağlantılama": "Stocking–Lord (Q1), ardışık çok gruplu (plink)", "Temel form": "X",
                      "Zincir": "Z→Y→X", "D": 1.7, "Bilimsel durum": lbl},
                tables={"Zincir bağlantılama sabitleri": const, "Form yapısı": cats,
                        "Gerçek puan eşitleme": pd.DataFrame({"x_puanı": tse["Y"]["score"], "theta": tse["Y"]["theta"],
                                                              "y_eşdeğeri": tse["Y"]["y_equivalent"], "z_eşdeğeri": tse["Z"]["y_equivalent"]}),
                        "Gözlenen puan eşitleme": pd.DataFrame({"x_puanı": ose["Y"]["score"], "y_eşdeğeri": ose["Y"]["y_equivalent"],
                                                                "z_eşdeğeri": ose["Z"]["y_equivalent"], "f(x)": ose["Y"]["fx"]})},
                warnings=["Zincir: Z, Y üzerinden X ölçeğine bileşik dönüşümle taşınır (A_ZX = A_YX·A_ZY, B_ZX = A_YX·B_ZY + B_YX); hata zincir boyunca birikir.",
                          "Gözlenen puan eşitlemede en düşük puan Kolen–Brennan sürekleştirmesini izler (plink 0'a sabitler). Çok kategorili bisektör, SE ve GA WITHHELD."])


def render_irt(equate):
    page = "Test Eşitleme: MTK Puan Eşitleme" if equate else "Test Eşitleme: MTK Bağlantılama"
    st.subheader("🔄 MTK Puan Eşitleme" if equate else "🔄 MTK Ölçek Bağlantılama")
    if not equate and st.radio("Bağlantılama girdisi",["Parametre tablosu","ML kalibrasyon paketleri"],key="eq_link_input",horizontal=True)=="ML kalibrasyon paketleri":
        return render_sampling_link()
    family = st.selectbox("Model ailesi", list(FAMILIES), key=f"eq_irt_family_{equate}")
    st.caption("NRM: yalnız Haebara bağlantılama (EXPERIMENTAL); puan eşitleme reddedilir. " + WITHHELD["NRM puan eşitleme; NRM Ortalama/Ortalama, Ortalama/Sigma, Stocking–Lord"])
    kind = FAMILIES[family][0]
    if kind == "nrm" and equate:
        st.error("NRM için puan eşitleme reddedilir: kategoriler sıralı değildir ve R'de belgelenmiş anlamlı bir puanlama yoktur."); return
    if equate and family in ("GRM", "GPCM") and st.checkbox("Üç form zincir puan eşitleme (X temel; Y→X, Z→Y→X; plink)", key="eq_irt_chain"):
        page = "Test Eşitleme: MTK Puan Eşitleme (zincir)"
        df, _ = _source("Üç form parametre tablosu (CSV)", "irt_grm3.csv" if family == "GRM" else "irt_gpcm3.csv",
                        "form (X/Y/Z), item, model, ncat, a, b1..b(k-1)", f"eq_chain_up_{family}")
        if st.button("Zincir eşitlemeyi çalıştır", key="eq_chain_run", type="primary"):
            st.session_state["eq_chain_requested"] = True
        if not st.session_state.get("eq_chain_requested"):
            return
        try:
            entry = _cached(page, _hash(df, (family,)), lambda: poly_chain_compute(df, family))
        except (ValueError, RuntimeError, KeyError) as e:
            st.error(f"Analiz reddedildi: {e}"); return
        _show(entry["result"]); _exports(page, "MTK Çok Kategorili Zincir Puan Eşitleme Raporu", entry, "equating"); return
    if not equate and kind == "dich" and st.checkbox("Çoklu form / grup ağı (3+ form: doğrudan, zincir, bisektör)", key="eq_irt_network"):
        return render_network(family)
    if kind == "mixed":
        dich, _ = _source("İki kategorili parametreler (CSV)", "irt_dich.csv", "form,item,a,b,c", f"eq_irt_up_d_{equate}")
        poly, _ = _source("GPCM parametreleri (CSV)", "irt_poly.csv", "form,item,model,ncat,a,b1..", f"eq_irt_up_p_{equate}")
        inputs = (dich, poly)
    else:
        ex = {"dich": "irt_dich.csv", "poly": "irt_poly.csv", "nrm": "act_nrm_xy.csv"}[kind]
        df, _ = _source("Madde parametre tablosu (CSV, iki form; ortak maddeler aynı kimlikle)", ex,
                        "form (X/Y), item, a, b, c  ·  çok kategorili: model, ncat, a, b1..b(k-1)", f"eq_irt_up_{kind}_{equate}")
        inputs = (df,)
    rasch = FAMILIES[family][1] in ("1PL", "PCM")
    method = "haebara" if kind == "nrm" else st.selectbox("Eşitlemede kullanılacak bağlantılama (A=1)", ["mean (A=1)", "haebara (A=1)", "stocking-lord (A=1)"],
                                                          format_func=LINK_TR.get, key=f"eq_irt_rmethod_{equate}") if rasch else st.selectbox("Eşitlemede kullanılacak bağlantılama", ["stocking-lord", "haebara", "mean/sigma", "mean/mean"],
                                                     format_func=LINK_TR.get, key=f"eq_irt_method_{equate}")
    symmetric = st.checkbox("Simetrik ölçüt (Q1+Q2)", key=f"eq_irt_sym_{equate}")
    w1 = st.slider("Sentetik popülasyon ağırlığı", 0., 1., .5, .05, key="eq_irt_w1") if equate else .5
    run_key = f"eq_irt_requested_{equate}"
    if st.button("Analizi çalıştır", key=f"eq_irt_run_{equate}", type="primary"):
        st.session_state[run_key] = True
    if not st.session_state.get(run_key):
        return
    try:
        forms = _mixed_forms(*inputs) if kind == "mixed" else _forms(inputs[0], family)
        entry = _cached(page, _hash(*inputs, (family, equate, method, w1, symmetric)),
                        lambda: irt_compute(forms, family, equate, method, w1, symmetric))
    except (ValueError, RuntimeError, KeyError) as e:
        st.error(f"Analiz reddedildi: {e}"); return
    _show(entry["result"]); _exports(page, "MTK Eşitleme/Bağlantılama Raporu", entry, "equating" if equate else "tcc")


@recorded
def network_compute(df, family, method, start, end, via):
    model = FAMILIES[family][1]; rasch = model == "1PL"
    names, forms = _multi_forms(df, model)
    if len(names) < 3:
        raise ValueError("Çoklu form ağı en az üç form gerektirir")
    direct = I.network(forms, method, THETA, WEIGHTS, rasch=rasch)
    path = [start] + ([via] if via else []) + [end]
    if len(set(path)) != len(path):
        raise ValueError("Geçersiz yol: formlar tekrarlanamaz")
    ch = I.chain(direct, path); back = I.chain(direct, path[::-1]); bis = I.bisector(direct, start, end)
    lbl = scope_label("network", family, method, False)
    rows = [dict(Bağlantı=f"{a}→{b}", A=v["A"], B=v["B"], Tür="doğrudan") for (a, b), v in sorted(direct.items())]
    rows += [dict(Bağlantı="→".join(path), A=ch["A"], B=ch["B"], Tür="zincir"),
             dict(Bağlantı="→".join(path[::-1]), A=back["A"], B=back["B"], Tür="ters zincir"),
             dict(Bağlantı=f"{start}→{end}", A=bis["A"], B=bis["B"], Tür="ağırlıksız bisektör (" + ", ".join(bis["paths"]) + ")")]
    inv = I.inverse(ch); roundtrip = I.compose(ch, back)
    return dict(meta={"Model ailesi": family, "Yöntem": LINK_TR[method], "Yol": "→".join(path), "Bilimsel durum": lbl},
                tables={"Bağlantılama ağı": pd.DataFrame(rows),
                        "Ters dönüşüm ve yön bağımlılığı": pd.DataFrame([dict(Gösterge="Zincirin matematiksel tersi", A=inv["A"], B=inv["B"]),
                                                                       dict(Gösterge="İleri∘ters zincir (1, 0 değilse yön bağımlı)", A=roundtrip["A"], B=roundtrip["B"])])},
                warnings=["Zincir bağlantılama hatayı biriktirir ve tek yönlü ölçütlerle yön bağımlıdır (ileri∘ters ≠ özdeşlik); bisektör yol ortalamasıdır. Ağırlıklı bisektör ve SE WITHHELD."])


def _multi_forms(df, model):
    names = sorted(df.form.astype(str).unique())
    rasch = model == "1PL"
    return names, {f: [_item("drm", [1. if rasch else float(r.a), float(r.b), float(r.c) if model == "3PL" else 0.], str(r["item"]))
                       for _, r in df[df.form.astype(str) == f].iterrows()] for f in names}


@recorded
def simultaneous_compute(df, family, method, base):
    model = FAMILIES[family][1]
    if not {"form", "item", "b"} <= set(df.columns):
        raise ValueError("Parametre tablosu 'form', 'item', 'a', 'b', 'c' sütunları gerektirir")
    names, forms = _multi_forms(df, model)
    if base not in names:
        raise ValueError("Referans form tabloda yok")
    r = I.simultaneous([forms[f] for f in names], names.index(base), method)
    lbl = scope_label("simultaneous", family, method)
    tab = pd.DataFrame([dict(Form=f, Dönüşüm=f"{f}→{base}", A=r["A"][i], B=r["B"][i], Referans="evet" if f == base else "")
                        for i, f in enumerate(names)])
    common = pd.DataFrame([dict(Madde=k, Formlar=", ".join(f for f in names if k in {i.id for i in forms[f]}))
                           for k in sorted({i.id for f in names for i in forms[f]})])
    common = common[common.Formlar.str.count(",") >= 1]
    meta = {"Model ailesi": family, "Yöntem": SIM_TR[method], "Referans (temel) form": base, "Bağlama türü": "eşzamanlı (tüm formlar birlikte)",
            "Ortak madde sayısı (≥2 form)": int(r["n_common"]), "Amaç fonksiyonu": r["objective"] if r["objective"] is not None else "— (moment yöntemi)",
            "Bilimsel durum": lbl}
    warnings = ["Eşzamanlı bağlama tüm formları tek bir en küçük kareler/amaç fonksiyonu ile ortak ölçeğe taşır; ikili ağ (doğrudan/zincir/bisektör) "
                "sonuçlarından farklıdır. θ_temel = A·θ_form + B. Olabilirlik tabanlı yöntem (lik) madde parametre kovaryansı gerektirir: WITHHELD. SE WITHHELD."]
    if lbl.startswith("LIMITED"):
        warnings.append("1PL için IRF/TRF: R equateMultiple nlminb bu fixture'da yakınsamadı; Python daha düşük amaç değerine ulaştı. Sertifikasız (LIMITED EVIDENCE).")
    return dict(meta=meta, tables={"Bağlantılama ağı": tab, "Ortak maddeler": common.reset_index(drop=True)}, warnings=warnings)


def render_network(family):
    page = "Test Eşitleme: MTK Bağlantılama (ağ)"
    df, _ = _source("Çoklu form parametre tablosu (CSV)", "irt_multi.csv", "form, item, a, b, c (ortak maddeler aynı kimlikle)", "eq_net_up")
    names = sorted(df.form.astype(str).unique()) if "form" in df else []
    rasch = FAMILIES[family][1] == "1PL"
    if st.radio("Bağlama türü", ["İkili ağ (doğrudan/zincir/bisektör)", "Eşzamanlı çoklu form (equateMultiple)"], key="eq_net_kind", horizontal=True).startswith("Eşzamanlı"):
        page = "Test Eşitleme: MTK Bağlantılama (eşzamanlı)"
        method = st.selectbox("Eşzamanlı yöntem", list(SIM_TR), format_func=SIM_TR.get, key="eq_sim_method")
        base = st.selectbox("Referans (temel) form", names, key="eq_sim_base")
        if st.button("Eşzamanlı bağlamayı çalıştır", key="eq_sim_run", type="primary"):
            st.session_state["eq_sim_requested"] = True
        if not st.session_state.get("eq_sim_requested"):
            return
        try:
            entry = _cached(page, _hash(df, (family, method, base)), lambda: simultaneous_compute(df, family, method, base))
        except (ValueError, RuntimeError, KeyError) as e:
            st.error(f"Analiz reddedildi: {e}"); return
        _show(entry["result"]); _exports(page, "MTK Eşzamanlı Çoklu Form Bağlantılama Raporu", entry, "network"); return
    opts = ["mean (A=1)", "haebara (A=1)", "stocking-lord (A=1)"] if rasch else ["stocking-lord", "haebara", "mean/sigma", "mean/mean", "mean/gmean"]
    method = st.selectbox("Bağlantılama yöntemi", opts, format_func=LINK_TR.get, key="eq_net_method")
    c1, c2, c3 = st.columns(3)
    start = c1.selectbox("Başlangıç formu", names, key="eq_net_start")
    end = c2.selectbox("Hedef (temel) form", names, index=min(2, max(len(names) - 1, 0)), key="eq_net_end")
    via = c3.selectbox("Ara form (zincir)", [""] + names, index=min(2, len(names)), key="eq_net_via")
    if st.button("Ağ bağlantılamasını çalıştır", key="eq_net_run", type="primary"):
        st.session_state["eq_net_requested"] = True
    if not st.session_state.get("eq_net_requested"):
        return
    try:
        entry = _cached(page, _hash(df, (family, method, start, end, via)), lambda: network_compute(df, family, method, start, end, via or None))
    except (ValueError, RuntimeError, KeyError) as e:
        st.error(f"Analiz reddedildi: {e}"); return
    _show(entry["result"]); _exports(page, "MTK Çoklu Form Bağlantılama Raporu", entry, "network")


def render_scope():
    st.subheader("🔄 Eşitleme: Kapsam ve Sertifika")
    st.caption(NOTE)
    st.markdown("**KTK**"); st.dataframe(pd.DataFrame(CTT_SCOPE), hide_index=True, use_container_width=True)
    st.markdown("**MTK**"); st.dataframe(pd.DataFrame(IRT_SCOPE), hide_index=True, use_container_width=True)
    st.markdown("**WITHHELD / KAPSAM DIŞI**")
    st.dataframe(pd.DataFrame([dict(Kapsam=k, Gerekçe=v) for k, v in WITHHELD.items()]), hide_index=True, use_container_width=True)


def render(page):
    {"Test Eşitleme: KTK": render_ctt, "Test Eşitleme: MTK Bağlantılama": lambda: render_irt(False),
     "Test Eşitleme: MTK Puan Eşitleme": lambda: render_irt(True), "Test Eşitleme: Kapsam ve Sertifika": render_scope}[page]()

def render_sampling_link():
    from core.equating_link_uncertainty import fingerprint
    from core.reproducible import public_call
    page="Test Eşitleme: MTK Bağlantılama (ML belirsizliği)"
    first=st.file_uploader("X — ML form paketi",type=["json"],key="eq_sampling_x")
    second=st.file_uploader("Y — ML form paketi",type=["json"],key="eq_sampling_y")
    if first is None or second is None:return
    try:
        x,y=json.loads(first.getvalue()),json.loads(second.getvalue())
        methods=["mean (A=1)"]if x.get("model")=="1PL_fixed"else["mean (A=1)","haebara","stocking-lord"]if x.get("model")=="PCM"else["haebara","stocking-lord"]
        method=st.selectbox("Bağlantılama yöntemi",methods,format_func=LINK_TR.get,key="eq_sampling_method")
        if x.get("model")=="PCM" and method!="mean (A=1)":st.warning("A serbest eğri hizalamasıdır; dönüştürülmüş eğimler 1/A olur. Sabit eğimli PCM/Rasch bağını koruyan A=1 yönteminin yerine geçmez.")
        independent=st.checkbox("Formlar farklı, bağımsız katılımcı kohortlarından kalibre edildi.",key="eq_sampling_independent")
        if st.button("Bağlantılama ve belirsizliği hesapla",key="eq_sampling_run"):st.session_state["eq_sampling_requested"]=True
        if not st.session_state.get("eq_sampling_requested"):return
        entry=_cached(page,_hash(x,y,method,independent,fingerprint()),lambda:public_call("core.equating_link_uncertainty","link",_numeric_packet(x),_numeric_packet(y),method,independent_forms_declared=independent))
    except(ValueError,KeyError,TypeError)as exc:
        st.error(str(exc));return
    _show(entry["result"]);_exports(page,"ML Bağlantılama Belirsizliği",entry,"tcc")

def _numeric_packet(packet):
    """Explicit uploaded numerical fields, not an invented producer or opaque serializer."""
    result=dict(packet)
    for field in("center","covariance"):result[field]=np.asarray(packet[field],dtype=float)
    return result
