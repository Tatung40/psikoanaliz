"""No calibration: human item-fit views must preserve raw inference and valid values."""
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
from docx import Document
from reports.itemfit_presentation import itemfit_frame, format_itemfit_docx, NOTE

@pytest.mark.parametrize("stat", ["S_X2", "S-X²", "Infit MNSQ"])
def test_all_withheld_columns_hidden_raw_unchanged(stat):
    raw = pd.DataFrame({stat: [2., 3.], "p": [np.nan, np.nan],
                        "p (BH-FDR)": [None, None],
                        "Durum": ["Çıkarım kapalı", "Hesaplanamadı: tekil bilgi matrisi"]})
    before = raw.copy(deep=True)
    shown = itemfit_frame(raw)
    assert list(shown) == [stat, "Durum"]
    assert shown.attrs["itemfit_presentation_note"] == NOTE
    assert shown.Durum.tolist() == before.Durum.tolist()
    pd.testing.assert_frame_equal(raw, before)
    assert not raw.attrs

def test_partial_p_and_adjusted_preserve_valid_values_and_no_decision_created():
    raw = pd.DataFrame({"S_X2": [1., 2.], "p_value": [.031, np.nan],
                        "p_value_adjusted": [.062, None], "Durum": ["Hesaplandı", "Yakınsamadı"]})
    shown = itemfit_frame(raw)
    assert shown.p_value.tolist() == [.031, "—"]
    assert shown.p_value_adjusted.tolist() == [.062, "—"]
    assert "Karar" not in shown
    assert shown.Durum.tolist() == raw.Durum.tolist()

def test_valid_p_and_non_itemfit_tables_unchanged():
    valid = pd.DataFrame({"S_X2": [1.], "p_value": [.25], "p_value_adjusted": [.5]})
    pd.testing.assert_frame_equal(itemfit_frame(valid), valid)
    other = pd.DataFrame({"Model": ["DIF"], "p_value": [np.nan]})
    pd.testing.assert_frame_equal(itemfit_frame(other), other)

def test_ui_csv_excel_and_word_use_same_rule_without_mutating_raw():
    from ui.presentation import clean_frame
    from reports.irt_b14_report import safe_frame, export_xlsx
    raw = pd.DataFrame({"Madde": ["M1", "M2"], "S_X2": [2., 3.],
                        "p_value": [.025, np.nan], "p_value_adjusted": [None, None],
                        "Durum": ["Hesaplandı", "Hesaplanamadı: tekil bilgi matrisi"]})
    shown = clean_frame(raw)
    human = safe_frame(raw)
    assert list(shown) == list(human)
    assert shown.p_value.tolist() == human.p_value.tolist() == [.025, "—"]
    csv = pd.read_csv(BytesIO(human.to_csv(index=False).encode("utf-8-sig")))
    excel = pd.read_excel(BytesIO(export_xlsx({"Madde uyumu": raw})))
    for frame in (csv, excel):
        assert "p_value_adjusted" not in frame
        assert float(frame.p_value.iloc[0]) == .025
        assert frame.p_value.iloc[1] == "—"
        assert frame.Durum.iloc[1] == raw.Durum.iloc[1]
    doc = Document()
    table = doc.add_table(rows=1, cols=len(raw.columns))
    for cell, name in zip(table.rows[0].cells, raw.columns):
        cell.text = name
    for record in raw.itertuples(index=False, name=None):
        for cell, value in zip(table.add_row().cells, record):
            cell.text = str(value)
    format_itemfit_docx(doc)
    buf = BytesIO()
    doc.save(buf)
    parsed = Document(BytesIO(buf.getvalue()))
    assert [c.text for c in parsed.tables[0].rows[0].cells] == list(human)
    assert parsed.tables[0].rows[2].cells[2].text == "—"
    assert parsed.tables[0].rows[2].cells[3].text == raw.Durum.iloc[1]
    assert sum(p.text == NOTE for p in parsed.paragraphs) == 1
    assert "p_value_adjusted" in raw and raw.p_value.isna().sum() == 1

def test_standard_word_export_calls_shared_formatter():
    from reports.academic_docx import standardize_document
    doc = Document()
    table = doc.add_table(rows=2, cols=3)
    for cell, text in zip(table.rows[0].cells, ["S-X²", "p", "Durum"]):
        cell.text = text
    for cell, text in zip(table.rows[1].cells, ["2", "—", "Hesaplanamadı: tekil bilgi matrisi"]):
        cell.text = text
    standardize_document(doc)
    assert all("p" not in [c.text for c in t.rows[0].cells] for t in doc.tables)
    assert "Hesaplanamadı: tekil bilgi matrisi" in "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
