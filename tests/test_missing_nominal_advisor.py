"""Nominal missingness is actual NA, never failure to parse a numeric score."""
import numpy as np
import pandas as pd
import pytest

from core import missing_advisor as A
from core.missing_imputation import apply


def nominal():
    return pd.DataFrame({"id": ["p1", "p2", "p3", "p4"],
                         "I1": ["A", "B", "C", "D"],
                         "I2": ["D", "C", "B", "A"],
                         "group": [1, 1, 2, 2]})


def test_complete_nrm_labels_are_not_fabricated_missing_values():
    frame = nominal(); before = frame.copy(deep=True)
    result = A.advise(frame, ["I1", "I2"], "MTK: Python mirt NRM")
    assert result["status"] == "none" and result["recommended"] is None
    assert result["pattern"]["missing_cells"] == 0
    assert result["pattern"]["missing_pct"] == 0
    assert result["pattern"]["complete_rows"] == 4
    assert result["pattern"]["all_missing_items"] == []
    assert result["pattern"]["data_type"] == "nominal"
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("page", ["MTK: Python mirt NRM", "MTK: NRM", "Bilinmeyen analiz"])
def test_real_nominal_missingness_permits_only_nonmetric_sensitivity_options(page):
    frame = nominal(); frame.loc[1, "I1"] = np.nan; frame.loc[3, "I2"] = np.nan
    before = frame.copy(deep=True)
    result = A.advise(frame, ["I1", "I2"], page)
    assert result["status"] == "action" and result["recommended"] is None
    assert result["pattern"]["missing_cells"] == 2
    assert result["pattern"]["missing_pct"] == 25
    assert result["pattern"]["complete_rows"] == 2
    assert result["pattern"]["rows_with_missing"] == 2
    assert result["pattern"]["all_missing_items"] == []
    assert set(result["allowed"]) == {"listwise", "mode"}
    assert {"zero", "median", "knn"} <= set(result["excluded"])
    assert "sıralama/mesafe varsaymaz" in result["allowed"]["mode"]
    assert "kesin olarak belirlenemez" in result["mechanism_note"]
    assert "Şema/kodlama" in result["value_type_note"]
    assert A.advise(frame, ["I1", "I2"], page) == result
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("codes", [[0, 1, 0, 1], [0, 1, 2, 3]])
def test_explicit_nrm_route_preserves_nominal_meaning_of_numeric_codes(codes):
    frame = pd.DataFrame({"I1": codes, "I2": list(reversed(codes))}, dtype=float)
    frame.loc[0, "I1"] = np.nan
    result = A.advise(frame, list(frame), "MTK: Python mirt NRM")
    assert result["pattern"]["data_type"] == "nominal"
    assert set(result["allowed"]) == {"listwise", "mode"}
    assert {"zero", "median", "knn"} <= set(result["excluded"])


def test_generic_model_name_does_not_guess_nominal_semantics_for_binary_codes():
    frame = pd.DataFrame({"I1": [0., 1., np.nan], "I2": [1., 0., 1.]})
    result = A.advise(frame, list(frame), "MTK: Python mirt 2PL")
    assert result["pattern"]["data_type"] == "binary"
    assert {"listwise", "mode", "zero", "knn"} == set(result["allowed"])
    assert result["recommended"] is None


def test_mixed_tokens_are_explicitly_preserved_not_coerced_to_missing():
    frame = pd.DataFrame({"I1": [1, "invalid-numeric-token", None, 2],
                          "I2": [0, 1, 1, 0]})
    before = frame.copy(deep=True)
    result = A.advise(frame, list(frame), "Bilinmeyen analiz")
    assert result["pattern"]["missing_cells"] == 1
    assert result["pattern"]["missing_pct"] == 12.5
    assert result["pattern"]["complete_rows"] == 3
    assert result["pattern"]["data_type"] == "nominal"
    assert set(result["allowed"]) == {"listwise", "mode"}
    assert "yazım hatası" in result["value_type_note"]
    assert "otomatik" in result["value_type_note"]
    assert frame.loc[1, "I1"] == "invalid-numeric-token"
    pd.testing.assert_frame_equal(frame, before)


def test_numeric_strings_keep_existing_numeric_classification_without_false_missingness():
    frame = pd.DataFrame({"I1": ["0", "1", None], "I2": ["1", "0", "1"]})
    result = A.advise(frame, list(frame), "MTK: Python mirt 2PL")
    assert result["pattern"]["missing_cells"] == 1
    assert result["pattern"]["data_type"] == "binary"
    assert "zero" in result["allowed"] and "knn" in result["allowed"]


def test_all_missing_nominal_item_still_refuses_inventing_a_category():
    frame = nominal(); frame["I2"] = np.nan
    result = A.advise(frame, ["I1", "I2"], "MTK: Python mirt NRM")
    assert result["pattern"]["missing_cells"] == 4
    assert result["pattern"]["all_missing_items"] == ["I2"]
    assert set(result["allowed"]) == {"listwise"}
    assert "mode" in result["excluded"]


def test_numeric_native_engine_support_is_not_laundered_into_nominal_label_support():
    frame = nominal(); frame.loc[0, "I1"] = np.nan
    result = A.advise(frame, ["I1", "I2"], "MTK: RSM")
    assert result["status"] == "action" and result["recommended"] is None
    assert set(result["allowed"]) == {"listwise", "mode"}
    assert "keep" in result["excluded"]


def test_nominal_mode_and_listwise_preserve_observed_values_ids_and_original_input():
    # apply(mode) uses the existing SimpleImputer most_frequent algorithm.
    frame = nominal(); frame.loc[1, "I1"] = np.nan; frame.loc[3, "I2"] = np.nan
    before = frame.copy(deep=True)
    out = apply(frame, ["I1", "I2"], "mode")
    assert out[["I1", "I2"]].notna().all().all()
    for name in ("I1", "I2"):
        observed = frame[name].notna()
        pd.testing.assert_series_equal(out.loc[observed, name], frame.loc[observed, name])
        assert set(out[name]) <= set(frame[name].dropna())
    pd.testing.assert_frame_equal(out[["id", "group"]], frame[["id", "group"]])
    pd.testing.assert_frame_equal(apply(frame, ["I1", "I2"], "keep"), frame)
    pd.testing.assert_frame_equal(apply(frame, ["I1", "I2"], "listwise"),
                                  frame.dropna(subset=["I1", "I2"]))
    pd.testing.assert_frame_equal(frame, before)
