"""Presentation-only checks: canonical numbers and failed-result reasons stay intact."""
import io

import pandas as pd
from ui import presentation as P


def test_routine_status_removed_without_mutating_analysis():
    original = pd.DataFrame({"Birey": ["1", "2"], "Yetenek (θ)": [0.125, -2.0],
                             "Durum": ["Hesaplandı; madde kestirimlerine koşullu (kesin olabilirlikle)",
                                       "Hesaplandı; madde kestirimlerine koşullu"]})
    copy = original.copy(deep=True)
    shown = P.clean_frame(original)
    pd.testing.assert_frame_equal(shown, original.drop(columns="Durum"))
    assert any("madde kestirimlerine koşulludur" in text for _, text in shown.attrs["presentation_notes"])
    csv = P.clean_export(original.to_csv(index=False), "text/csv")
    assert list(pd.read_csv(io.StringIO(csv)).columns) == ["Birey", "Yetenek (θ)"]
    pd.testing.assert_frame_equal(original, copy)


def test_failure_and_scientific_decisions_are_not_hidden():
    original = pd.DataFrame({"Madde": ["M1", "M2"], "b": [1., float("nan")],
                             "Durum": ["Hesaplandı", "Hesaplanamadı"]})
    assert "Durum" in P.clean_frame(original)
    assert "Hesaplanamadı" in P.clean_export(original.to_csv(index=False), "text/csv")
    original["Durum"] = ["DIF var", "DIF yok"]
    assert "Durum" in P.clean_frame(original)


def test_gtheory_keeps_existing_state_rule(monkeypatch):
    monkeypatch.setattr(P, "_generalizability_page", lambda: True)
    original = pd.DataFrame({"Madde": ["M1", "M2"], "b": [1., 2.], "Durum": ["Hesaplandı", "Çalıştı"]})
    pd.testing.assert_frame_equal(P.clean_frame(original), original)


def test_status_cleaning_workbook():
    from openpyxl import load_workbook
    original = pd.DataFrame({"Birey": ["1", "2"], "theta": [1.25, -0.5],
                             "Durum": ["Hesaplandı; maddelere koşullu", "Hesaplandı; maddelere koşullu"]})
    out = io.BytesIO()
    original.to_excel(out, index=False)
    cleaned = P.clean_export(out.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    sheet = load_workbook(io.BytesIO(cleaned)).active
    assert list(sheet.values) == [("Birey", "theta"), ("1", 1.25), ("2", -0.5)]
    assert sheet["A1"].comment and "koşulludur" in sheet["A1"].comment.text


def test_routine_states_in_non_irt_summary():
    original = pd.DataFrame({"İstatistik": ["a", "b"], "Değer": [0.8, 0.7],
                             "Hesaplama durumu": ["Hesaplandı", "Başarılı"]})
    pd.testing.assert_frame_equal(P.clean_frame(original), original.drop(columns="Hesaplama durumu"))


def test_constant_model_is_not_a_repeated_result_column_but_comparison_is():
    original = pd.DataFrame({"Madde": ["M1", "M2"], "b": [1., 2.], "Model": ["2PL", "2PL"]})
    assert "Model" not in P.clean_export(original.to_csv(index=False), "text/csv").splitlines()[0]
    comparison = original.assign(AIC=[100, 101])
    assert "Model" in P.clean_frame(comparison)


def test_qualifications_and_convergence_cannot_be_swallowed_by_a_success_prefix():
    frame = pd.DataFrame({"Madde": ["A", "B"], "Kestirim": [.125, .125],
                          "Durum": ["Hesaplandı; SH hesaplanamadı"] * 2,
                          "Yakınsama": [True, False]})
    pd.testing.assert_frame_equal(P.clean_frame(frame), frame, check_exact=True)
    assert P.clean_export(frame.to_csv(index=False), "text/csv") == frame.to_csv(index=False)
    frame["Durum"] = "Computed; conditional on item estimates (information singular)"
    assert P.clean_frame(frame)["Durum"].equals(frame["Durum"])


def test_single_numeric_estimate_and_raw_archive_are_preserved():
    from zipfile import ZipFile
    from docx import Document
    raw = pd.DataFrame({"Madde": ["A"], "Kestirim": [0.123456789012345], "Durum": ["Çalıştı"]})
    expected = raw.iloc[:, :2]
    pd.testing.assert_frame_equal(P.clean_frame(raw), expected, check_exact=True)
    doc = Document()
    table = doc.add_table(2, 3)
    for row, values in zip(table.rows, (raw.columns, raw.iloc[0])):
        for cell, value in zip(row.cells, values):
            cell.text = str(value)
    word = io.BytesIO()
    doc.save(word)
    book = io.BytesIO()
    raw.to_excel(book, index=False)
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        for name in ("raw/data.csv", "results.csv"):
            archive.writestr(name, raw.to_csv(index=False))
        archive.writestr("results.docx", word.getvalue())
        archive.writestr("results.xlsx", book.getvalue())
        archive.writestr("scripts/analysis.py", b"# untouched")
    with ZipFile(io.BytesIO(P.clean_export(payload.getvalue(), "application/zip"))) as archive:
        assert archive.read("scripts/analysis.py") == b"# untouched"
        assert archive.read("raw/data.csv") == raw.to_csv(index=False).encode()
        assert archive.read("results.csv") == expected.to_csv(index=False).encode()
        shown = Document(io.BytesIO(archive.read("results.docx"))).tables[0]
        assert [c.text for c in shown.rows[1].cells] == ["A", "0.123456789012345"]
        pd.testing.assert_frame_equal(pd.read_excel(io.BytesIO(archive.read("results.xlsx"))), expected, check_exact=True)


def test_cross_sheet_formula_and_gt_exports_stay_byte_exact(monkeypatch):
    from openpyxl import Workbook
    book = Workbook()
    book.active.append(["Madde", "Durum", "b"])
    book.active.append(["A", "Hesaplandı", 0.125])
    book.create_sheet("Reference")["A1"] = "=Sheet!C2"
    out = io.BytesIO()
    book.save(out)
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    assert P.clean_export(out.getvalue(), mime) == out.getvalue()
    monkeypatch.setattr(P, "_generalizability_page", lambda: True)
    raw = pd.DataFrame({"Madde": ["A", "B"], "Model": ["ML", "ML"], "Durum": ["Çalıştı", "Hesaplandı"]})
    assert P.clean_export(raw.to_csv(index=False), "text/csv") == raw.to_csv(index=False)
    xlsx = io.BytesIO()
    raw.to_excel(xlsx, index=False)
    assert P.clean_export(xlsx.getvalue(), mime) == xlsx.getvalue()


def test_heading_terminology_is_bilingual_and_gt_is_isolated(monkeypatch):
    from ui.i18n import translate
    monkeypatch.setattr(P, "_generalizability_page", lambda: False)
    for source, tr, en in [("Politomöz", "Çok kategorili", "Polytomous"),
                           ("Dikotomöz", "İki kategorili", "Dichotomous"),
                           ("Bağlantılama", "Test Bağlama", "Test Linking"),
                           ("Standart hata", "Standart Hata (SH)", "Standard Error (SE)"),
                           ("Güven aralığı", "Güven Aralığı (GA)", "Confidence Interval (CI)")]:
        assert P.heading(source) == tr
        assert translate(P.heading(source), "en") == en
    monkeypatch.setattr(P, "_generalizability_page", lambda: True)
    assert P.heading("Standart hata") == "Standart hata"


def test_standalone_uncertainty_qualification_matches_across_data_formats():
    raw = pd.DataFrame({"Birey": [1, 2], "Yetenek (θ)": [.25, -.125], "SH (θ)": [.5, .25],
                        "Durum": ["Hesaplandı; madde kestirimlerine koşullu"] * 2})
    book = io.BytesIO()
    raw.to_excel(book, index=False)
    xlsx = P.clean_export(book.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    csv = P.clean_export(raw.to_csv(index=False), "text/csv")
    for parsed in (pd.read_csv(io.StringIO(csv)), pd.read_excel(io.BytesIO(xlsx))):
        pd.testing.assert_frame_equal(parsed, raw, check_exact=True)
    shown = P.clean_frame(raw)
    assert len(shown.attrs["presentation_notes"]) == 1
    pd.testing.assert_frame_equal(shown, raw.iloc[:, :3], check_exact=True)


def test_titled_views_preserve_values_and_do_not_relabel_the_source():
    from ui.result_panels import titled
    from ui.i18n import translate
    raw = pd.DataFrame({"a": [1 / 3, -1e-15]}, index=["M1", "M2"])
    raw.attrs["title"] = "LoadingMatrix"
    view = titled(raw, "Madde ayırt edicilik vektörleri")
    assert raw.attrs["title"] == "LoadingMatrix"
    assert translate(view.attrs["title"], "en") == "Item discrimination vectors"
    pd.testing.assert_frame_equal(view, raw, check_exact=True)


def test_academic_report_keeps_row_ids_and_refusal_text(monkeypatch):
    from docx import Document
    from reports.academic_docx import standardize_document
    monkeypatch.setattr(P, "_generalizability_page", lambda: False)
    doc = Document()
    doc.add_heading("Tablolar", level=1)
    table = doc.add_table(3, 3)
    rows = [("Item", "Estimate", "Status"), ("Engine", "0.125", "Computed"),
            ("PARTIAL", "", "Not estimated because the information matrix was singular.")]
    for row, values in zip(table.rows, rows):
        for cell, value in zip(row.cells, values):
            cell.text = value
    standardize_document(doc)
    assert [tuple(c.text for c in r.cells) for r in doc.tables[0].rows] == rows


def test_uniform_nonconvergence_survives_table_and_standalone_files():
    frame = pd.DataFrame({"Item": ["A", "B"], "Converged": [False, False]})
    view = P.clean_frame(frame)
    assert list(view["Item"]) == ["A", "B"]
    assert ("", "Tablodaki kestirimler yakınsamadı.") in view.attrs["presentation_notes"]
    assert P.clean_export(frame.to_csv(index=False), "text/csv") == frame.to_csv(index=False)
    assert P.clean_export("Converged: False", "text/plain") == "Converged: False"
    buf = io.BytesIO()
    frame.to_excel(buf, index=False)
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    pd.testing.assert_frame_equal(pd.read_excel(io.BytesIO(P.clean_export(buf.getvalue(), mime))), frame,
                                  check_exact=True, check_dtype=False)
