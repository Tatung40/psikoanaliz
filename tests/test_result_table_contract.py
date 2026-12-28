"""Result tables show results: repeated descriptive columns are not shown, information that varies is never lost."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ui.presentation import clean_export, clean_frame

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TERM = "Madde kestirimlerine koşullu posterior SS; örnekleme SH/GA değil"


def people(status=("Hesaplandı; koşullu",) * 3):
    return pd.DataFrame({"Birey": [1, 2, 3], "Ham puan": [4, 5, 6], "Yetenek (θ)": [-.123456789, .1, 1 / 3],
                         "SH (θ)": [.41, .42, .43], "Yöntem": "EAP", "Model": "GRM", "Belirsizlik türü": TERM,
                         "Durum": list(status), "Quadrature max fark": [1e-9, 2e-9, 3e-9]})


def test_person_table_shows_results_and_writes_the_repeated_explanation_once():
    raw = people(); before = raw.copy(deep=True); shown = clean_frame(raw)
    assert list(shown) == ["Birey", "Ham puan", "Yetenek (θ)", "SH (θ)", "Quadrature max fark"]
    assert shown.attrs["presentation_notes"] == [("Belirsizlik türü", TERM)]
    pd.testing.assert_frame_equal(raw, before, check_exact=True)
    pd.testing.assert_frame_equal(shown, raw[list(shown)], check_exact=True)


def test_reasons_for_missing_results_stay_in_the_table():
    reason = "Uç yanıt örüntüsü: sonlu MLE yok"
    shown = clean_frame(people(("Hesaplandı; koşullu", reason, "Hesaplandı; koşullu")))
    assert shown["Durum"][1] == reason
    for state in (reason, "Yanıt yok; puan bastırıldı", "DESCRIPTIVE / NOT CERTIFIED", "Puan hesaplandı; belirsizlik doğrulanamadı"):
        assert clean_frame(people((state,) * 3))["Durum"].eq(state).all()


def test_developer_state_is_not_a_result_column():
    dif = pd.DataFrame({"Item": ["M1", "M2"], "Method": ["MH", "SIBTEST"], "Status": "IMPLEMENTED / NOT CERTIFIED", "p": [.2, .03]})
    assert list(clean_frame(dif)) == ["Item", "Method", "p"]
    assert clean_export(dif.to_csv(index=False), "text/csv").splitlines()[0] == "Item,Method,p"


@pytest.mark.parametrize("table", [
    pd.DataFrame({"Model": ["1PL", "2PL"], "LogLik": [-10., -9.], "AIC": [22., 24.]}),
    pd.DataFrame({"Madde": ["M1", "M2"], "Model": ["GRM", "GRM"], "LogLik": [-5., -6.], "AIC": [12., 14.]}),
    pd.DataFrame({"Madde": ["M1", "M2"], "Model": ["GRM", "drm"], "p0": [1., 2.]}),
    pd.DataFrame({"Madde": ["M1", "M2"], "Model": ["Rasch", "Rasch"], "Etki": [.1, .2], "p": [.4, .5], "p (BH)": [.5, .5]}),
    pd.DataFrame({"Model": ["Rasch"], "N": [300]}),
    pd.DataFrame({"Araç": ["A", "B"], "Model": ["2020", "2020"], "Durum": ["CERTIFIED", "CERTIFIED"]}),
])
def test_model_identifiers_and_user_tables_are_kept(table):
    pd.testing.assert_frame_equal(clean_frame(table), table)


def test_limitation_replaces_its_code_everywhere():
    table = pd.DataFrame({"Madde": ["M1", "M2"], "SH": [np.nan, np.nan], "SH yöntemi": "oakes",
                          "Sınırlılık": "Madde SH için 61 düğüm, 1e-8 tolerans ve 1000 veya 5000 yineleme sınırı gerekir.",
                          "Tanı kodu": "PRECISION"})
    shown = clean_frame(table)
    assert list(shown) == ["Madde", "SH", "SH yöntemi"]
    assert shown.attrs["presentation_notes"] == [("Sınırlılık", table["Sınırlılık"][0])]
    header = clean_export(table.to_csv(index=False), "text/csv").splitlines()[0]
    assert header == "Madde,SH,SH yöntemi,Sınırlılık"
    english = table.set_axis(["Item", "SE", "SE method", "Limitation", "Diagnostic code"], axis=1)
    assert clean_export(english.to_csv(index=False), "text/csv").splitlines()[0] == "Item,SE,SE method,Limitation"
    assert list(clean_frame(table.drop(columns="Sınırlılık"))) == ["Madde", "SH", "SH yöntemi", "Tanı kodu"]


@pytest.mark.parametrize("names", [{}, {"Birey": "Person", "Yetenek (θ)": "Ability (θ)", "Yöntem": "Method", "Durum": "Status"}])
def test_data_files_identify_their_model_and_scoring_rule(names):
    from openpyxl import load_workbook
    raw = people().rename(columns=names); text = clean_export(raw.to_csv(index=False), "text/csv")
    assert text == raw.to_csv(index=False)
    book = io.BytesIO(); raw.to_excel(book, index=False)
    sheet = load_workbook(io.BytesIO(clean_export(book.getvalue(), XLSX))).active
    assert [c.value for c in sheet[1]] == list(raw)


@pytest.mark.parametrize("names", [("Birey", "Yetenek (θ)", "Yöntem", "Model"), ("Person", "Ability (θ)", "Method", "Model")])
def test_word_person_table_keeps_the_scoring_rule_without_a_repeated_model(names):
    from docx import Document
    doc = Document(); table = doc.add_table(3, 4)
    for row, values in zip(table.rows, (names, ("1", "0.12", "EAP", "GRM"), ("2", "0.34", "EAP", "GRM"))):
        for cell, value in zip(row.cells, values): cell.text = value
    out = io.BytesIO(); doc.save(out)
    shown = Document(io.BytesIO(clean_export(out.getvalue(), DOCX))).tables[0]
    assert [[c.text for c in row.cells] for row in shown.rows] == [list(names[:3]), ["1", "0.12", "EAP"], ["2", "0.34", "EAP"]]


@pytest.mark.parametrize("locale,note", [("tr", "Belirsizlik türü: " + TERM), ("en", "Uncertainty type: ")])
def test_page_shows_the_note_once_and_never_filters_the_loaded_data(locale, note):
    from streamlit.testing.v1 import AppTest

    def page():
        import pandas as pd
        import streamlit as st
        from tests.test_result_table_contract import people
        from ui.presentation import install
        install()
        st.session_state["raw_df"] = pd.DataFrame({"Birey": [1, 2], "Model": ["A", "A"], "Durum": ["CERTIFIED", "CERTIFIED"]})
        st.dataframe(st.session_state["raw_df"])
        st.dataframe(people())
    app = AppTest.from_function(page); app.session_state["_presentation_locale"] = locale; app.run()
    assert not app.exception and app.dataframe[0].value.shape == (2, 3)
    assert "Model" not in app.dataframe[1].value
    captions = [c.value for c in app.caption]
    assert len(captions) == 1 and captions[0].startswith(note) and (TERM in captions[0]) == (locale == "tr")


@pytest.mark.parametrize("subject", ["mirt.fscores GH61 değerleri", "GH241 koşullu posterior"])
def test_person_score_note_is_a_complete_sentence_and_not_a_warning(subject):
    from ui.i18n import translate
    from ui.presentation import PERSON_NOTE, clean, route
    source = Path(__file__).resolve().parents[1].joinpath("ui/irt_python_library_view.py").read_text(encoding="utf-8")
    text = f"{subject}, kanıtlanmış hata sınırlı integralle denetlenir; 1e-6’dan fazla sapan değer değiştirilir."
    assert text in source
    shown, _ = clean("N(0,1) EAP; SH(θ) posterior SS’dir, bilgi SEM’i değildir. " + text, "caption")
    assert shown == PERSON_NOTE and route("caption", shown) == "caption"
    assert translate(shown, "en").startswith("Ability values are checked against an integral with a proved error bound")
