"""Small deterministic Gaussian-EM/Little numerical and refusal contracts; no Monte Carlo."""
import numpy as np
import pandas as pd
import pytest

from core import missing_gaussian as G


def incomplete():
    x = np.array([[-1.1, .4, 1.0], [.2, -.7, .3], [.9, .1, -1.2],
                  [1.7, 1.2, .8], [-.4, -1.1, -.8], [.3, .8, 1.5],
                  [1.1, np.nan, .6], [np.nan, -.2, -.4],
                  [-.8, .9, np.nan], [.7, np.nan, -.1]])
    frame = pd.DataFrame(x, columns=["x", "y", "z"], index=[f"row{j}" for j in range(len(x))])
    frame["id"] = [f"P{j}" for j in range(len(x))]
    return frame


def fit(frame, columns=("x", "y", "z"), **kwargs):
    return G.fit_em(frame, columns, variable_types=["continuous"] * len(columns),
                    assume_normal=True, **kwargs)


def test_complete_data_is_gaussian_ml_not_unbiased_covariance():
    frame = incomplete().iloc[:6].copy()
    result = fit(frame)
    x = frame[["x", "y", "z"]].to_numpy()
    assert result["status"] == "CONVERGED" and result["converged"]
    np.testing.assert_allclose(result["mean"], x.mean(axis=0), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(result["covariance"], np.cov(x, rowvar=False, bias=True), atol=1e-12, rtol=1e-12)
    assert result["imputed_cells"] == 0 and result["max_scaled_score"] < 1e-10
    pd.testing.assert_frame_equal(result["data"], frame)
    test = G.little_mcar(frame, ["x", "y", "z"], variable_types=["continuous"] * 3,
                         assume_normal=True, fit_result=result)
    assert test["df"] == 0 and test["p"] is None and test["status"] == "NOT_APPLICABLE"


def test_one_em_step_matches_conditional_first_and_second_moments():
    x = np.array([[1., 2.], [3., np.nan], [np.nan, 4.]])
    mean = np.zeros(2); covariance = np.array([[4., 2.], [2., 9.]])
    actual_mean, actual_covariance = G._em_step(x, mean, covariance)
    expected_mean = np.array([44 / 27, 2.5])
    expected_second = np.array([[1162 / 243, 181 / 54], [181 / 54, 121 / 12]])
    np.testing.assert_allclose(actual_mean, expected_mean, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual_covariance, expected_second - np.outer(expected_mean, expected_mean),
                               atol=1e-12, rtol=1e-12)


def test_observed_loglik_score_matches_independent_central_differences():
    x = incomplete()[["x", "y", "z"]].to_numpy()
    mu = np.array([.1, -.2, .3])
    covariance = np.array([[1.4, .2, .1], [.2, 1.1, -.1], [.1, -.1, 1.7]])
    gmu, gcov = G._observed_score(x, mu, covariance)
    step = 1e-6
    for j in range(3):
        direction = np.eye(3)[j] * step
        fd = (G._observed_loglik(x, mu + direction, covariance) -
              G._observed_loglik(x, mu - direction, covariance)) / (2 * step)
        assert fd == pytest.approx(gmu[j], abs=1e-6, rel=1e-6)
    for row, col in [(0, 0), (0, 1), (1, 2), (2, 2)]:
        direction = np.zeros((3, 3)); direction[row, col] = step
        if row != col: direction[col, row] = step
        fd = (G._observed_loglik(x, mu, covariance + direction) -
              G._observed_loglik(x, mu, covariance - direction)) / (2 * step)
        assert fd == pytest.approx(gcov[row, col] * (1 if row == col else 2), abs=1e-6, rel=1e-6)


def test_incomplete_fit_has_pd_covariance_monotone_observed_ll_and_preserves_data():
    frame = incomplete(); before = frame.copy(deep=True)
    result = fit(frame)
    assert result["converged"] and result["status"] == "CONVERGED", result["reason"]
    assert np.linalg.eigvalsh(result["covariance"]).min() > 0
    history = np.asarray(result["loglik_history"])
    allowed_roundoff = 64 * np.finfo(float).eps * np.maximum(1, np.maximum(abs(history[:-1]), abs(history[1:])))
    assert np.all(np.diff(history) >= -allowed_roundoff)
    assert result["imputed_cells"] == 4
    assert result["data"][["x", "y", "z"]].notna().all().all()
    for col in ("x", "y", "z"):
        observed = frame[col].notna()
        pd.testing.assert_series_equal(result["data"].loc[observed, col], frame.loc[observed, col])
    pd.testing.assert_series_equal(result["data"]["id"], frame["id"])
    pd.testing.assert_frame_equal(frame, before)


def test_all_blank_rows_are_excluded_counted_and_never_silently_imputed():
    frame = incomplete()
    frame.loc["all_blank", ["x", "y", "z", "id"]] = [np.nan, np.nan, np.nan, "original-id"]
    result = fit(frame)
    assert result["converged"] and result["n_used"] == 10 and result["n_total"] == 11
    assert result["all_missing_rows"] == 1
    assert result["data"].loc["all_blank", ["x", "y", "z"]].isna().all()
    assert result["data"].loc["all_blank", "id"] == "original-id"


@pytest.mark.parametrize("declared", ["nominal", "ordinal", "binary", "unknown"])
def test_noncontinuous_declarations_are_refused_without_guessing_from_codes(declared):
    frame = incomplete()
    with pytest.raises(ValueError, match="continuous"):
        G.fit_em(frame, ["x", "y"], variable_types=["continuous", declared], assume_normal=True)


def test_schema_and_normal_assumption_are_explicit_and_finite_values_required():
    frame = incomplete()
    with pytest.raises(ValueError, match="variable_types"):
        G.fit_em(frame, ["x", "y"], variable_types=None, assume_normal=True)
    refused = G.fit_em(frame, ["x", "y"], variable_types=["continuous"] * 2)
    assert not refused["converged"] and refused["data"] is None
    frame.loc["row0", "x"] = np.inf
    with pytest.raises(ValueError, match="Sonsuz"):
        fit(frame)
    string_frame = pd.DataFrame({"x": ["valid-category", "other"], "y": [1, 2]})
    with pytest.raises(ValueError, match="metin"):
        G.fit_em(string_frame, list(string_frame), variable_types=["continuous"] * 2, assume_normal=True)


@pytest.mark.parametrize("kind", ["all_blank", "all_blank_column", "constant", "singular", "no_joint_pairs"])
def test_nonidentified_or_singular_cases_refuse_without_ridge_or_pinv(kind):
    if kind == "all_blank":
        frame = pd.DataFrame(np.full((8, 2), np.nan), columns=["x", "y"])
    elif kind == "all_blank_column":
        frame = pd.DataFrame({"x": np.arange(8.), "y": np.full(8, np.nan)})
    elif kind == "constant":
        frame = pd.DataFrame({"x": np.arange(8.), "y": np.full(8,2.5)})
    elif kind == "singular":
        frame = pd.DataFrame({"x": np.arange(8.), "y": 2 * np.arange(8.)})
    else:
        frame = pd.DataFrame({"x": [1., 2., 3., 4., np.nan, np.nan, np.nan, np.nan],
                              "y": [np.nan, np.nan, np.nan, np.nan, 1., 2., 3., 4.]})
    result = fit(frame, ["x", "y"])
    assert not result["converged"] and result["data"] is None and result["status"] == "REFUSED"
    test = G.little_mcar(frame, ["x", "y"], variable_types=["continuous"] * 2,
                         assume_normal=True, fit_result=result)
    assert test["p"] is None and test["statistic"] is None


def test_nonconvergence_cannot_supply_imputed_data_or_an_inferential_pvalue():
    frame = incomplete()
    result = fit(frame, max_iter=1, tol=1e-12)
    assert not result["converged"] and result["status"] == "NOT_CONVERGED"
    assert result["data"] is None and result["iterations"] == 1
    test = G.little_mcar(frame, ["x", "y", "z"], variable_types=["continuous"] * 3,
                         assume_normal=True, max_iter=1, tol=1e-12, fit_result=result)
    assert test["p"] is None


def test_little_uses_same_fit_once_and_raw_pattern_df_with_no_mcar_acceptance_claim(monkeypatch):
    frame = incomplete(); fitted = fit(frame)
    def must_not_refit(*args, **kwargs):
        raise AssertionError("Little must reuse supplied actual EM result.")
    monkeypatch.setattr(G, "fit_em", must_not_refit)
    test = G.little_mcar(frame, ["x", "y", "z"], variable_types=["continuous"] * 3,
                         assume_normal=True, fit_result=fitted)
    assert test["fit"] is fitted and test["status"] == "ASYMPTOTIC"
    # Complete pattern (3 dimensions) + three different two-variable patterns.
    assert test["df"] == 3 + 2 + 2 + 2 - 3
    assert test["statistic"] >= 0 and 0 <= test["p"] <= 1
    assert test["p_status"].startswith("ASYMPTOTIC")
    assert "MCAR kanıtı değildir" in " ".join(test["warnings"])
    changed = frame.copy(); changed.loc["row0", "x"] += .01
    stale = G.little_mcar(changed, ["x", "y", "z"], variable_types=["continuous"] * 3,
                          assume_normal=True, fit_result=fitted)
    assert stale["status"] == "REFUSED" and stale["p"] is None and stale["statistic"] is None


@pytest.mark.parametrize("assume_normal", ["True", 1, None])
def test_truthy_nonboolean_assumption_cannot_bypass_gate_even_with_saved_fit(assume_normal):
    frame = incomplete(); fitted = fit(frame)
    with pytest.raises(ValueError, match="bool"):
        G.little_mcar(frame, ["x", "y", "z"], variable_types=["continuous"] * 3,
                     assume_normal=assume_normal, fit_result=fitted)


def test_near_collinear_pd_covariance_refuses_at_declared_scaled_condition_limit():
    rho = 1 - 1e-10
    covariance = np.array([[1., rho], [rho, 1.]])
    assert np.linalg.eigvalsh(covariance).min() > 0
    with pytest.raises(ValueError, match="koşul"):
        G._factor(covariance)
    # The guard is expressed on a correlation matrix, not arbitrary units.
    scaling = np.diag([1e3, 1e-3])
    with pytest.raises(ValueError, match="koşul"):
        G._factor(scaling @ covariance @ scaling)
    x = np.arange(12.)
    frame = pd.DataFrame({"x": x, "y": x + 1e-6 * np.sin(x)})
    result = fit(frame, ["x", "y"])
    assert result["status"] == "REFUSED" and result["data"] is None
    assert not result["converged"]


def test_saved_solution_mutations_cannot_reuse_original_input_signature():
    import copy
    frame = incomplete()
    original = fit(frame)
    assert original["converged"] and original["output_signature"]
    for field in ("mean", "covariance", "loglik"):
        changed = copy.deepcopy(original)
        if field == "mean": changed["mean"][0] += .1
        elif field == "covariance": changed["covariance"][0, 0] *= 1.1
        else: changed["loglik"] += 1
        result = G.little_mcar(frame, ["x", "y", "z"], variable_types=["continuous"] * 3,
                              assume_normal=True, fit_result=changed)
        assert result["status"] == "REFUSED" and result["statistic"] is None and result["p"] is None
        assert "imzası değişti" in result["reason"]


def test_complex_values_cannot_silently_lose_imaginary_component():
    x=pd.DataFrame({"x":[1+1j,2+2j,3+3j],"y":[2.,3.,5.]})
    with pytest.raises(ValueError,match="Karmaşık"):
        G.fit_em(x,list(x),variable_types={c:"continuous" for c in x},assume_normal=True)


def test_coarse_stopping_cannot_open_little_inference():
    x=incomplete();cols=["x","y","z"];types={c:"continuous" for c in cols}
    fitted=G.fit_em(x,cols,variable_types=types,assume_normal=True,tol=1.)
    assert fitted["converged"] and fitted["max_scaled_score"]>1e-7
    result=G.little_mcar(x,cols,variable_types=types,assume_normal=True,tol=1.,fit_result=fitted)
    assert result["p"] is None and result["p_status"]=="WITHHELD"
