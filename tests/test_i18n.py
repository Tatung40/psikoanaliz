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
