"""Regression tests for the theta audit (run against original and patched trees). Oracle: oracle_3pl_scores.json (40-digit)."""
import itertools, json, os, warnings, numpy as np, pytest
import theta as T
from fx import A, B, C3, expected_data
HERE = os.path.dirname(__file__); ORC = json.load(open(os.path.join(HERE, "oracle_3pl_scores.json")))
PATS = np.array(list(itertools.product([0, 1], repeat=6)), float)
X2 = expected_data(A, B, N=2000)

def test_ml_scores_equivariant_under_metric_change():         # E: theta' = s theta + t
    m0, m1 = T.fit(X2, "2PL", tol=1e-9, max_iter=5000), T.fit(X2, "2PL", tol=1e-9, max_iter=5000, prior_mean=50.0, prior_sd=10.0)
    pats = np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [0, 1, 0, 1, 0, 0]], float)
    t0, s0 = T.score(pats, m0.a, m0.b, m0.c, m0.d, method="ML")
    t1, s1 = T.score(pats, m1.a, m1.b, m1.c, m1.d, method="ML", prior_mean=50.0, prior_sd=10.0)
    np.testing.assert_allclose(t1, 10 * t0 + 50, atol=1e-5); np.testing.assert_allclose(s1, 10 * s0, rtol=1e-5)

@pytest.mark.parametrize("method", ["EAP", "MAP"])
def test_model_score_uses_calibrated_metric(method):
    m0, m1 = T.fit(X2, "2PL", tol=1e-9, max_iter=5000), T.fit(X2, "2PL", tol=1e-9, max_iter=5000, prior_mean=50.0, prior_sd=10.0)
    t0, _ = m0.score(PATS[:8], method=method); t1, _ = m1.score(PATS[:8], method=method)
    np.testing.assert_allclose(t1, 10 * t0 + 50, atol=1e-4)

def test_3pl_ml_nonexistent_mle_is_nan():                     # E: e^{a(b2-b1)} >= (1-c)/c  =>  logL strictly decreasing
    with warnings.catch_warnings(): warnings.simplefilter("ignore")
    th, se = T.score(np.array([[0., 1.]]), np.array([1.7, 1.7]), np.array([-1., 1.]), np.array([.25, .25]), np.ones(2), method="ML")
    assert np.isnan(th[0]) and np.isnan(se[0])

def test_3pl_ml_never_returns_a_wrong_finite_value():
    with warnings.catch_warnings(): warnings.simplefilter("ignore")
    th, _ = T.score(PATS, A, B, C3, np.ones(6), method="ML")
    ref = np.array([np.nan if v is None else v for v in ORC["ml_3pl"]])
    fin = np.isfinite(th)
    assert np.all(np.isfinite(ref[fin])), "finite ML where the supremum is not attained"
    np.testing.assert_allclose(th[fin], ref[fin], atol=1e-6)
    assert np.all(np.isnan(th[np.isfinite(ref) & (np.abs(ref) < 6)]) == False)   # every existing in-range MLE is found

def test_3pl_map_matches_oracle():
    th, _ = T.score(PATS, A, B, C3, np.ones(6), method="MAP"); np.testing.assert_allclose(th, ORC["map_3pl"], atol=1e-6)

def test_3pl_item_se_never_reported_as_zero():
    X3 = expected_data(A, B, C3, N=3000); m = T.fit(X3, "3PL", tol=1e-9, max_iter=100000)
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); se = m.standard_errors(X3)
    for k in ("a", "b", "c"):
        assert not np.any(se[k] == 0.0), f"SE({k}) reported as exactly 0"
