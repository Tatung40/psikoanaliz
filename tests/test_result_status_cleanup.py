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
