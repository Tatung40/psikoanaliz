import inspect
import io
import re
from string import Formatter

import numpy as np
import pandas as pd
import pytest

from ui.i18n import CATALOG, LANGUAGE_KEY, language, t, label, localized_frame, translate, frame, export_bytes

FIELDS = lambda v: {f for _, f, _, _ in Formatter().parse(v) if f}


def test_catalog_complete_pairs_and_placeholders():
    for key, row in CATALOG.items():
        assert set(row) == {"tr", "en"} and all(isinstance(v, str) and v for v in row.values()), key
        if key.startswith("fmt."):
            assert set(re.findall(r"\{(\d+)\}", row["tr"])) == set(re.findall(r"\{(\d+)\}", row["en"])), key
        elif not key.startswith("ui."):
            assert FIELDS(row["tr"]) == FIELDS(row["en"]), key
    assert language({}) == "tr" and language({LANGUAGE_KEY: "en"}) == "en"
    with pytest.raises(KeyError): t("not.registered")
    with pytest.raises(ValueError): t("nav.home", "de")


def test_full_static_coverage_audit_is_complete():
    from tools.audit_i18n import audit
    result = audit()
    assert result["status"] == "COMPLETE", result["unresolved"][:5]
    assert result["candidates"] > 4000


def test_translation_is_presentation_only_and_turkish_is_identity():
    text = "Kestirim tamamlandı (2.5 sn)."
    assert translate(text, "tr") == text
    assert translate(text, "en") == "Estimation completed (2.5 s)."
    assert translate("Analiz başarısız: Yakınsama sağlanmadı; geçerli akademik model raporu oluşturulamaz.", "en") == \
        "Analysis failed: No convergence; a valid academic model report cannot be produced."
    assert translate(3.14, "en") == 3.14 and translate("Madde", "en", keep=frozenset({"Madde"})) == "Madde"


def test_presentation_never_translates_user_data_or_changes_numeric_values():
    data = pd.DataFrame({"Parametre": ["Ana Sayfa", "Kullanım Kılavuzu"], "Kestirim": [np.pi, np.nan]})
    out = localized_frame(data, {"Kestirim": "result.estimate"}, "en")
    assert list(out.columns) == ["Parametre", "Estimate"]
    pd.testing.assert_series_equal(out["Parametre"], data["Parametre"])
    np.testing.assert_array_equal(out["Estimate"].to_numpy(), data["Kestirim"].to_numpy())
    assert list(data.columns) == ["Parametre", "Kestirim"] and label("Ana Sayfa", "en") == "Home"
    shown = frame(pd.DataFrame({"Madde": ["Kişiler", "M2"], "Kestirim": [1.25, -0.5]}), "en", keep=frozenset({"Kişiler"}))
    assert list(shown.columns) == ["Item", "Estimate"] and list(shown["Item"]) == ["Kişiler", "M2"]
    np.testing.assert_array_equal(shown["Estimate"].to_numpy(), [1.25, -0.5])


def test_exports_translate_text_cells_only():
    csv = "Madde,Kestirim\nM1,1.2345678901\n".encode("utf-8-sig")
    out = export_bytes(csv, "sonuc.csv", locale="en").decode("utf-8-sig")
    assert out.splitlines() == ["Item,Estimate", "M1,1.2345678901"]
    import docx
    document = docx.Document(); document.add_paragraph("Madde Analizi"); document.add_paragraph("0.123456789")
    raw = io.BytesIO(); document.save(raw)
    back = docx.Document(io.BytesIO(export_bytes(raw.getvalue(), "rapor.docx", locale="en")))
    assert [p.text for p in back.paragraphs] == ["Item Analysis", "0.123456789"]
    zipped = b"PK\x03\x04 provenance"
    assert export_bytes(zipped, "paket.zip", locale="en") is zipped


def test_installed_wrappers_keep_streamlit_signatures_for_capture_layers():
    from ui.i18n import install
    from streamlit.delta_generator import DeltaGenerator
    install()
    for name in ("selectbox", "markdown", "dataframe", "download_button", "pyplot"):
        assert "self" in inspect.signature(getattr(DeltaGenerator, name)).parameters


def test_language_switch_does_not_refit_or_reset_canonical_widget_values():
    from streamlit.testing.v1 import AppTest
    script = """
import streamlit as st
from ui.i18n import install, render_language_selector
install()
from ui.presentation import install as presentation; presentation()
render_language_selector(st)
model = st.selectbox("Model", ["Rasch", "2PL"])
rule = st.radio("Kayıp veri", ["listwise (Kayıp verisi olan katılımcıyı tamamen sil)", "Hesapla"], key="rule")
reps = st.number_input("Bootstrap tekrar sayısı", 10, 500, 50)
if st.session_state.get("fitted") != (model, rule, reps):
    st.session_state["fits"] = st.session_state.get("fits", 0) + 1
    st.session_state["fitted"] = (model, rule, reps)
st.markdown("Kestirim tamamlandı (2 sn).")
"""
    app = AppTest.from_string(script).run()
    app.selectbox[0].set_value("2PL").run(); app.number_input[0].set_value(77).run()
    fits = app.session_state["fits"]
    app.radio[0].set_value("en").run()
    assert not app.exception and app.session_state["fits"] == fits
    assert (app.selectbox[0].value, app.number_input[0].value) == ("2PL", 77)
    assert app.radio[1].value == "listwise (Kayıp verisi olan katılımcıyı tamamen sil)"
    assert app.radio[1].options[0] == "listwise (Delete participants with missing data entirely)"
    assert app.number_input[0].label == "Number of bootstrap replications"
    assert [m.value for m in app.markdown] == ["Estimation completed (2 s)."]
    app.radio[0].set_value("tr").run()
    assert app.session_state["fits"] == fits and app.selectbox[0].value == "2PL"


@pytest.mark.parametrize("source,english", [
    ("Sayısal çözücü", "Numerical Solver"),
    ("Hesapla", "Calculate"),
    ("Model karşılaştırması", "Model Comparison"),
    ("Birey Yetenek Kestirimleri", "Person Ability Estimates"),
    ("Birey Parametreleri (2)", "Person Parameters (2)"),
    ("Test bilgi fonksiyonu", "Test Information Function"),
    ("Akademik Rapor (4PL)", "Academic Report (4PL)"),
    ("Academic Rapor (4PL)", "Academic Report (4PL)"),
    ("📍 Etkin sayfa: **İki Kategorili Modeller › 2PL**", "📍 Active page: **Dichotomous Models › 2PL**"),
    ("Parametre SH/GA — CSV", "Parameter SE/CI — CSV"),
])
def test_runtime_generated_presentation_labels(source, english):
    assert translate(source, "en") == english


def test_audit_detects_ascii_only_turkish_and_rejects_partial_translation():
    from tools.audit_i18n import has_turkish, resolved
    assert has_turkish("Hesapla")
    assert has_turkish("Person Parameters — rapor")
    assert not has_turkish("Parameter SE/CI")
    assert resolved({"path": "ui/example.py", "source": "Person Parameters — rapor"}) is None


def test_styled_results_and_pandas_strings_are_localized_on_copies():
    source = pd.DataFrame({"Madde": pd.Series(["Hesapla", "Puanlama"], dtype="string"),
                           "Kestirim": [np.pi, np.nan]})
    shown = frame(source.style.format(precision=6), "en", keep=frozenset({"Puanlama"}))
    assert list(shown.data.columns) == ["Item", "Estimate"]
    assert shown.data["Item"].tolist() == ["Calculate", "Puanlama"]
    np.testing.assert_array_equal(shown.data["Estimate"], source["Kestirim"])
    assert list(source.columns) == ["Madde", "Kestirim"]
    assert source["Madde"].tolist() == ["Hesapla", "Puanlama"]
    assert translate("Person Parameters", "tr") == "Birey Parametreleri"


def test_formula_workbook_and_canonical_downloads_remain_byte_identical():
    import openpyxl
    from ui.i18n import _wrap
    book = openpyxl.Workbook()
    book.active.title = "Sonuclar"
    book.active["A1"] = "Madde"
    book.active["B1"] = "=COUNTA(Sonuclar!A1)"
    blob = io.BytesIO()
    book.save(blob)
    exact = blob.getvalue()
    assert export_bytes(exact, "report.xlsx", locale="en") is exact

    import ui.i18n as i18n
    from unittest.mock import patch

    def download(self, label, data, file_name=None, mime=None, key=None):
        return label, data

    payload = b"Madde,Hesapla\nM01,4\n"
    with patch.object(i18n, "current", return_value="en"):
        wrapped = _wrap(download, "download_button")
        assert wrapped(object(), "Hesapla", payload, "example.csv", key="examples_data_2PL") == ("Calculate", payload)
        assert wrapped(object(), "Hesapla", payload, "replay.csv", key="repro_bundle") == ("Calculate", payload)


@pytest.mark.parametrize("locale", ["tr", "en"])
def test_dataframe_localizes_labels_without_renaming_arrow_fields(locale):
    from unittest.mock import patch
    import ui.i18n as i18n

    def dataframe(self, data, column_config=None, column_order=None):
        return data, column_config, column_order

    key = "Method" if locale == "tr" else "Madde"
    expected = "Yöntem" if locale == "tr" else "Item"
    source = pd.DataFrame({key: ["Wald DIF"], "p_adj": [0.123456789012345]})
    config = {key: {"help": "Hesapla"}, "p_adj": None}
    with patch.object(i18n, "current", return_value=locale), patch.object(i18n, "protected", return_value=frozenset()):
        shown, cfg, order = i18n._wrap(dataframe, "dataframe")(object(), source, config, [key])
    pd.testing.assert_frame_equal(source, shown)
    assert cfg[key]["label"] == expected
    assert cfg[key]["help"] == ("Hesapla" if locale == "tr" else "Calculate")
    assert cfg["p_adj"] is None and order == [key] and "label" not in config[key]


def test_plot_titles_use_catalog_and_never_change_source_points_or_notation():
    from unittest.mock import patch
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    import ui.i18n as i18n

    plot = go.Figure(go.Scatter(x=[-1.0, 0.0, 1.0], y=[0.25, 0.5, 0.75]))
    plot.update_layout(title="Test bilgi fonksiyonu", xaxis_title="θ")
    shown = i18n.figure(plot, "en", keep=frozenset())
    assert shown.layout.title.text == "Test Information Function"
    assert shown.layout.xaxis.title.text == "θ"
    assert list(shown.data[0].x) == list(plot.data[0].x)
    assert list(shown.data[0].y) == list(plot.data[0].y)
    assert plot.layout.title.text == "Test bilgi fonksiyonu"
    fig, ax = plt.subplots()
    ax.set_title("Test bilgi fonksiyonu")
    try:
        with patch.object(i18n, "current", return_value="en"), patch.object(i18n, "protected", return_value=frozenset()):
            with i18n.matplotlib_text(fig):
                assert ax.get_title() == "Test Information Function"
        assert ax.get_title() == "Test bilgi fonksiyonu"
    finally:
        plt.close(fig)


def test_map_warning_translation_retains_the_model_selection_limitation():
    warning = ("logLik/AIC/BIC değerleri MAP noktasındadır; standart ML maksimumuna "
               "dayalı model seçimi olarak yorumlanmamalıdır.")
    assert translate(warning, "tr") == warning
    rendered = translate(warning, "en")
    assert "MAP estimate" in rendered and "do not interpret" in rendered and "standard ML maximum" in rendered


@pytest.mark.parametrize(("locale", "labels", "previous"), [
    ("tr", ["Omnibus", "Tekdüze", "Tekdüze olmayan"], "Nonuniform"),
    ("en", ["Omnibus", "Uniform", "Nonuniform"], "Tekdüze olmayan"),
])
def test_pinned_dif_choices_translate_only_the_keyed_selectbox(monkeypatch, locale, labels, previous):
    import streamlit as st
    from ui import i18n
    options = ("omnibus", "uniform", "nonuniform")
    state, observed = {}, {}
    monkeypatch.setattr(st, "session_state", state)
    monkeypatch.setattr(i18n, "current", lambda: locale)
    monkeypatch.setattr(i18n, "protected", frozenset)

    def raw(label, options, format_func=str, key=None, on_change=None):
        observed[key] = [format_func(value) for value in options]
        state[key] = previous if key == "dc_lr_test" else options[-1]
        on_change()
        return state[key]

    wrapped = i18n._wrap(raw, "selectbox")
    assert wrapped("Method", options, key="dc_lr_test") == "nonuniform"
    assert state["dc_lr_test"] == "nonuniform"
    assert wrapped("User categories", options, key="user_column") == "nonuniform"
    assert observed == {"dc_lr_test": labels, "user_column": list(options)}


@pytest.mark.parametrize(("locale", "titles"), [
    ("tr", ("Referans", "Odak")), ("en", ("Reference", "Focal")),
])
def test_dif_group_labels_translate_without_renaming_group_values(monkeypatch, locale, titles):
    from ui import i18n
    groups = ("Referans", "Odak")
    monkeypatch.setattr(i18n, "current", lambda: locale)
    monkeypatch.setattr(i18n, "protected", lambda: frozenset(groups))

    def raw(label, options, format_func=str, key=None):
        return label, tuple(map(format_func, options))

    wrapped = i18n._wrap(raw, "selectbox")
    for key, source, shown in zip(("dc_ref", "dc_focal", "b34_ref", "b34_foc"), groups * 2, titles * 2):
        assert wrapped(source, groups, key=key) == (shown, groups)
        assert wrapped(source, groups, key="uploaded_column") == (source, groups)


def test_academic_docx_section_headings_localized():
    import io, docx
    from reports.academic_docx import SECTION_ORDER
    from ui.i18n import export_bytes
    d = docx.Document()
    for h in SECTION_ORDER: d.add_heading(h, level=1)
    b = io.BytesIO(); d.save(b); raw = b.getvalue()
    heads = lambda data: [p.text for p in docx.Document(io.BytesIO(data)).paragraphs]
    assert heads(export_bytes(raw, "r.docx", locale="tr")) == list(SECTION_ORDER)
    en = heads(export_bytes(raw, "r.docx", locale="en"))
    for tr, want in (("Notlar", "Notes"), ("Bulgular", "Findings"), ("Kaynaklar", "References")):
        assert en[SECTION_ORDER.index(tr)] == want and tr not in en


@pytest.mark.parametrize("source, english", [
    ("5. Kategorik Uyum", "5. Categorical Agreement"),
    ("Desen", "Design"),
    ("Uzun", "Long"),
    ("Lojistik regresyon", "Logistic regression"),
    ("GRM Akademik Rapor", "GRM Academic Report"),
    ("Gözlenen Puan DIF Akademik Rapor", "Observed-score DIF Academic Report"),
    ("Gözlenen Puan DIF Academic Report", "Observed-score DIF Academic Report"),
    ("eksik yok (tam çiftler)", "no missing values (complete pairs)"),
    ("eksik yok", "no missing values"),
    ("wide veya kategori-sıklık", "wide or category-frequency"),
    ("eksik yok; her birimde aynı puanlayıcı sayısı", "no missing values; same number of raters per unit"),
    ("Cohen Kappa (κ)  — Cohen Kappa (κ) = 0.672; 40 birim ve 2 puanlayıcı. %95 GA [0.480, 0.865].",
     "Cohen Kappa (κ)  — Cohen Kappa (κ) = 0.672; 40 units and 2 raters. 95% CI [0.480, 0.865]."),
    ("R lme4 2.1-0 ve jsonlite gereklidir; otomatik paket kurulmaz.",
     "R lme4 2.1-0 and jsonlite are required; packages are not installed automatically."),
])
def test_uat_localizes_runtime_labels_without_changing_canonical_values(source, english):
    assert translate(source, "en") == english
    assert translate(source, "tr") == source
    assert translate(source, "en", keep=frozenset({source})) == source


def test_bold_chart_titles_reused_headings_and_table_heads_are_localized():
    from core.test_statistics import compute_frequency_distribution
    from ui.i18n import figure
    from ui.charts import apply_academic_layout
    import plotly.graph_objects as go
    chart = apply_academic_layout(go.Figure(), "Madde Güçlük İndeksleri (p) Dağılımı", "Maddeler", "Güçlük İndeksi (p)")
    assert figure(chart, "en", frozenset()).layout.title.text == "<b>Distribution of Item Difficulty Indices (p)</b>"
    assert chart.layout.title.text == "<b>Madde Güçlük İndeksleri (p) Dağılımı</b>"
    # Section headings become plain expander labels in the presentation layer.
    for source in ("⚖️ KTK Düzeyinde Madde Güçlük Farkı (Δp) Taraması", "📊 Grup Puan Karşılaştırması (sınıf)"):
        assert translate("#### " + source, "en") == "#### " + translate(source, "en")
        assert translate(source, "en") != source and translate(source, "tr") == source
    table = compute_frequency_distribution(pd.Series([1, 2, 2, 3]))
    shown = frame(table, "en", frozenset())
    assert {"Cumulative Frequency", "Cumulative Percent (%)", "Percentile Rank (PR)"} <= set(shown.columns)
    assert "Kümülatif Frekans" in table.columns and (shown.to_numpy() == table.to_numpy()).all()


def test_result_columns_assigned_in_the_application_have_catalog_entries():
    """Column labels assigned after a table is built are not visible to the literal scan of tools/audit_i18n.py."""
    import ast
    from pathlib import Path
    root, missing = Path(__file__).resolve().parents[1], {}
    for path in [root / "app.py", *(root / "core").glob("*.py"), *(root / "ui").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str) and re.search("[çğıöşüÇĞİÖŞÜ]", node.slice.value)
                    and translate(node.slice.value, "en") == node.slice.value):
                missing[node.slice.value] = f"{path.name}:{node.lineno}"
    assert not missing


@pytest.mark.parametrize("bic", [(100, 101, 104), (120, 103, 100), (100, 109, 130)])
@pytest.mark.parametrize("reason", ["yakınsamadı", "çalıştırılmadı", None])
def test_model_comparison_paragraph_is_translated_completely(bic, reason):
    from core.irt_model_comparison import MODELS, four_pl_gate, interpretation
    reason = reason or four_pl_gate(300, 8, 3)[1]
    for eligible in ((1, 1, 1, 0), (1, 1, 0, 0), (0, 0, 0, 0)):
        rows = [dict(Model=m, eligible=bool(e), reason=reason, AIC=100. + 5 * k * (-1) ** k, BIC=float(b), k=8 * (k + 1), boundary=0)
                for k, (m, e, b) in enumerate(zip(MODELS, eligible, (*bic, 140)))]
        source = interpretation(rows)
        shown = translate(source, "en")
        assert not re.search("[çğıöşüÇĞİÖŞÜ]", shown), shown
        assert re.findall(r"\d+\.\d\d", shown) == re.findall(r"\d+\.\d\d", source)


@pytest.mark.parametrize(("locale", "expected"), [
    ("en", ("Mean total score of the other items", "Observed category proportion")),
    ("tr", ("Diğer maddelerin ortalama toplam puanı", "Gözlenen kategori oranı")),
])
def test_native_chart_axis_labels_are_localized(monkeypatch, locale, expected):
    from ui import i18n
    monkeypatch.setattr(i18n, "current", lambda: locale)
    monkeypatch.setattr(i18n, "protected", frozenset)

    def raw(data, *, x_label=None, y_label=None):
        return x_label, y_label

    wrapped = i18n._wrap(raw, "line_chart")
    assert wrapped(pd.DataFrame({"A": [1.]}), x_label="Diğer maddelerin ortalama toplam puanı",
                   y_label="Gözlenen kategori oranı") == expected
