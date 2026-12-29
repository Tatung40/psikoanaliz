"""One projection for the screen, accessible tables, chart and bilingual report files."""

import io
import json
import re
import zipfile

import numpy as np
import pandas as pd

EN = {
    "Analiz ve veri özeti": "Analysis and data summary",
    "Bağlama Sabitleri": "Linking constants",
    "Ortak (Çapa) Maddeler": "Anchor items",
    "Ortak maddeler": "Anchor items",
    "X · Özgün madde parametreleri": "X · Original item parameters",
    "Y · Özgün madde parametreleri": "Y · Original item parameters",
    "X · Y ölçeğinde madde parametreleri": "X · Items on the Y scale",
    "Test karakteristik eğrileri": "Test characteristic curves",
    "Kategori olasılıkları": "Category probabilities",
    "Gerçek puan eşitleme": "True-score equating",
    "Gözlenen puan eşitleme": "Observed-score equating",
    "Y puan dağılımı": "Y score distribution",
    "Bağlama ağı": "Linking network",
    "Ters dönüşüm ve yön bağımlılığı": "Inverse and direction effects",
    "Puan dönüşüm tablosu": "Score conversion table",
    "Bant genişlikleri": "Bandwidths",
    "Form yapısı": "Form structure",
    "Zincir bağlama sabitleri": "Chain linking constants",
    "Bağlama belirsizliği": "Linking uncertainty",
    "AB kovaryansı": "A/B covariance",
    "Koşullu A/B bölgesi": "Conditional A/B region",
    "Koşul": "Condition",
    "Kapsam": "Scope",
    "Alan": "Field",
    "Değer": "Value",
    "Madde": "Item",
    "Kategori": "Category",
    "Yöntem": "Method",
    "Bağlantı": "Link",
    "Tür": "Type",
    "Dönüşüm": "Transformation",
    "Referans": "Reference",
    "Formlar": "Forms",
    "Parametre": "Parameter",
    "Gösterge": "Diagnostic",
    "Bant": "Bandwidth",
    "X (önce)": "X (original)",
    "X (Y ölçeğinde)": "X on Y scale",
    "X puanı": "X score",
    "Y eşdeğeri": "Y equivalent",
    "Z eşdeğeri": "Z equivalent",
    "En yüksek puan": "Maximum score",
    "%95 GA alt": "95% CI lower",
    "%95 GA üst": "95% CI upper",
    "SEE (analitik, EG)": "SEE (analytical, EG)",
    "SEE (kernel, analitik EG)": "SEE (kernel, analytical EG)",
    "SEE (kernel, analitik SG/NEAT)": "SEE (kernel, analytical SG/NEAT)",
    "Mahalanobis sınırı (kare)": "Squared Mahalanobis limit",
    "Sıra": "Order",
}
COLUMNS = {
    "theta": "θ",
    "x_puanı": "X puanı",
    "y_eşdeğeri": "Y eşdeğeri",
    "z_eşdeğeri": "Z eşdeğeri",
    "En_yüksek_puan": "En yüksek puan",
    "Duzen": "Sıra",
    "Kosul": "Koşul",
    "Mahalanobis_kare_siniri": "Mahalanobis sınırı (kare)",
}
VALUES = {
    "doğrudan": "direct",
    "zincir": "chain",
    "ters zincir": "reverse chain",
    "evet": "yes",
    "Zincirin matematiksel tersi": "Mathematical inverse",
    "İleri∘ters zincir (1, 0 değilse yön bağımlı)": "Round trip (direction effect if different from identity)",
}


def tables(result, locale):
    """Keep the numerical result unchanged and use the same labels in all formats."""
    en = locale == "en"
    tr = lambda s: EN.get(s, s) if en else s
    out = {}
    for name, raw in result["tables"].items():
        if raw.empty:
            continue
        name = {
            "Bağlantılama belirsizliği": "Bağlama belirsizliği",
            "Kosullu_AB_Bolgesi": "Koşullu A/B bölgesi",
        }.get(name, name)
        frame = raw.drop(columns=["Sertifika"], errors="ignore").copy()
        # The application Word renderer omits constant model labels. Use
        # the summary once in every format. Keep per-item mixed labels.
        if "Model" in frame and frame["Model"].nunique() == 1:
            frame.drop(columns=["Model"], inplace=True)
        if en:
            for col in ("Tür", "Bağlantı", "Gösterge", "Referans", "Kosul"):
                if col in frame:
                    frame[col] = frame[col].map(
                        lambda s: VALUES.get(s, s)
                        .replace("ağırlıksız bisektör", "unweighted bisector")
                        .replace("doğrudan", "direct")
                        .replace("zincir bileşimi", "chain composition")
                        if isinstance(s, str)
                        else s
                    )
            if "Kosul" in frame:
                frame["Kosul"] = (
                    "Asymptotic 95% Wald region for independent forms and an interior ML solution. Finite-sample coverage unverified."
                )
        if "Method" in frame and not en:
            frame["Method"] = "Koşullu asimptotik noktasal %95 Wald aralığı"
            frame.rename(columns={"Method": "Yöntem"}, inplace=True)
        frame.columns = [tr(COLUMNS.get(c, c)) for c in frame.columns]
        out[tr(name)] = frame
    return out


def figure(kind, result, locale):
    from matplotlib.figure import Figure

    en = locale == "en"
    fig = Figure(figsize=(7.4, 4.2), layout="constrained")
    ax = fig.subplots()
    if kind == "equating":
        for name, tab in result["tables"].items():
            if "y_eşdeğeri" not in tab:
                continue
            label = EN.get(name, name) if en else name
            x, y = tab["x_puanı"], tab["y_eşdeğeri"]
            ax.plot(x, y, marker=".", ms=4, label=label)
            for column in tab:
                if column.startswith("SEE ("):
                    ax.errorbar(x, y, yerr=tab[column], fmt="none", capsize=2, elinewidth=0.6, label="±1 SEE")
            if "%95 GA alt" in tab:
                ax.fill_between(
                    x, tab["%95 GA alt"], tab["%95 GA üst"], alpha=0.15, label="95% CI" if en else "%95 GA"
                )
            if "z_eşdeğeri" in tab:
                ax.plot(x, tab["z_eşdeğeri"], marker=".", label=label + " (Z)")
        lo, hi = ax.get_xlim()
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="Identity" if en else "Özdeşlik")
        ax.set(xlabel=EN["X puanı"] if en else "X puanı", ylabel="Equivalent score" if en else "Eşdeğer puan")
    elif kind == "network":
        tab = result["tables"]["Bağlama ağı"]
        ax.bar(range(len(tab)), tab["A"], color="#12645c")
        ax.set_xticks(
            range(len(tab)),
            tab["Bağlantı" if "Bağlantı" in tab else "Dönüşüm"],
            rotation=45,
            ha="right",
            fontsize=7,
        )
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set_ylabel("A")
    elif kind == "nrm":
        tab = result["tables"]["Kategori olasılıkları"]
        first = tab.Madde.iloc[0]
        for k, g in tab[tab.Madde == first].groupby("Kategori"):
            (line,) = ax.plot(g.theta, g["P(X → Y)"], label=f"X · {k}")
            ax.plot(g.theta, g["P(Y)"], "--", color=line.get_color(), label=f"Y · {k}")
        ax.set(xlabel="θ (Y)", ylabel="Probability" if en else "Olasılık", title=str(first))
    else:
        tab = result["tables"]["Test karakteristik eğrileri"]
        for col in tab:
            if col != "theta":
                ax.plot(tab.theta, tab[col], label=EN.get(col, col) if en else col)
        ax.set(xlabel="θ", ylabel="Expected score" if en else "Beklenen puan")
    if kind != "network":
        ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)
    return buf.getvalue()


def safe(v):
    """Escape formula-capable text only. Preserve signed numerical values."""
    return "'" + v if isinstance(v, str) and re.match(r"^[\s\ufeff]*[=+\-@]", v) else v


def _safe(frame):
    return frame.apply(lambda s: s.map(safe) if not pd.api.types.is_numeric_dtype(s) else s)


def _word(title, summary, tabs, notes, png, en):
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    doc.add_heading(title, 1)
    for k, v in summary.items():
        doc.add_paragraph(f"{k}: {v}")
    for text in notes:
        doc.add_paragraph(text)
    doc.add_picture(io.BytesIO(png), width=Inches(5.8))
    for name, frame in tabs.items():
        doc.add_heading(name, 2)
        # Keep large grids in the complete spreadsheets. Never truncate silently.
        sample = frame.head(80)
        if len(sample) < len(frame):
            doc.add_paragraph(
                (
                    f"First 80 of {len(frame)} rows. Full table in CSV and Excel."
                    if en
                    else f"{len(frame)} satırın ilk 80'i. Tüm tablo CSV ve Excel dosyalarında."
                )
            )
        t = doc.add_table(rows=1, cols=len(frame.columns))
        t.style = "Table Grid"
        for cell, label in zip(t.rows[0].cells, frame.columns):
            cell.text = str(label)
        for row in sample.itertuples(index=False, name=None):
            for cell, v in zip(t.add_row().cells, row):
                cell.text = "—" if pd.isna(v) else f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def terms(value):
    """One term for linking in every export; the archived engine labels themselves stay unchanged."""
    if isinstance(value, str):
        return value.replace("Bağlantılama", "Bağlama").replace("bağlantılama", "bağlama")
    if isinstance(value, dict):
        return {terms(k): terms(v) for k, v in value.items()}
    return [terms(v) for v in value] if isinstance(value, (list, tuple)) else value


def bundle(entry, title, summary, notes, tabs, png, locale):
    result = entry["result"]
    en = locale == "en"
    word = _word(title, summary, tabs, notes, png, en)
    manifest = dict(
        input_sha256=entry["key"],
        language=locale,
        summary=summary,
        notes=notes,
        diagnostics=terms(result["meta"]),
        warnings=terms(result["warnings"]),
    )
    encode = lambda obj: json.dumps(
        obj,
        ensure_ascii=False,
        indent=1,
        allow_nan=False,
        default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v),
    ).encode()
    book = io.BytesIO()
    data = {}
    with pd.ExcelWriter(book, engine="openpyxl") as writer:
        intro = pd.DataFrame(
            [*summary.items(), *(("Note" if en else "Not", s) for s in notes)],
            columns=["Field", "Value"] if en else ["Alan", "Değer"],
        )
        _safe(intro).to_excel(writer, sheet_name="Scope" if en else "Kapsam", index=False)
        for name, frame in tabs.items():
            sheet = re.sub(r"[/\\?*:\[\]]", " ", name)[:31]
            if sheet in writer.sheets:
                raise ValueError("Duplicate worksheet name")
            protected = _safe(frame)
            protected.to_excel(writer, sheet_name=sheet, index=False)
            data[name] = protected.to_csv(index=False, lineterminator="\n")
    csv = ("\n".join(f"# {k}\n{v}" for k, v in data.items())).encode("utf-8-sig")
    manifest = encode(manifest)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, content in (
            ("sonuclar.csv", csv),
            ("sonuclar.xlsx", book.getvalue()),
            ("akademik_rapor.docx", word),
            ("grafik.png", png),
            ("manifest.json", manifest),
        ):
            z.writestr(path, content)
        for name, values in data.items():
            z.writestr("csv/" + re.sub(r"[/\\?*:]", " ", name) + ".csv", values.encode("utf-8-sig"))
        if result.get("raw_bootstrap") is not None:
            z.writestr("bootstrap_frekanslari.json", encode(result["raw_bootstrap"]))
    return dict(csv=csv, xlsx=book.getvalue(), docx=word, png=png, manifest=manifest, zip=out.getvalue())
