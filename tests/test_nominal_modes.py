"""NRM: exact MLE existence and finite-domain WLE mode check against base R. No fitting."""
from pathlib import Path
import numpy as np, pandas as pd, pytest
from core.irt_nominal_modes import certify_wle, diagnose, nominal_mle, wle_objective, _items
from tests.test_polytomous_person_methods import archive

HERE = Path(__file__).resolve().parents[1] / "validation/nominal_modes"
ITEMS = {k: (g[[f"a{i}" for i in range(4)]].to_numpy(), g[[f"b{i}" for i in range(4)]].to_numpy())
         for k, g in pd.read_csv(HERE / "ITEMS.csv").groupby("set")}
R = pd.read_csv(HERE / "RESPONSES.csv").join(pd.read_csv(HERE / "REFERENCE.csv"))


def rows(name):
    a, b = ITEMS[name]
    for r in R[R.set == name].itertuples():
        yield a, b, np.array([getattr(r, f"x{j + 1}") for j in range(len(a))], float), r


def test_mle_matches_base_R_and_status_follows_the_slope_sum():
    for name in ITEMS:
        for a, b, x, r in rows(name):
            q = nominal_mle(a, b, x)
            if np.isnan(r.mle):
                assert q["status"] in ("supremum_at_-inf", "supremum_at_+inf", "nonidentifiable") and np.isnan(q["theta"])
            else:
                assert q["status"] == ("finite" if -6 < r.mle < 6 else "outside_bounds")
                np.testing.assert_allclose([q["theta"], q["SE"]], [r.mle, r.se], rtol=1e-8, atol=1e-8)


def test_archived_minimum_and_maximum_labels_are_interior_and_true_extremes_are_not():
    a, b = ITEMS["archived"]
    for label in (0, 3):
        assert nominal_mle(a, b, np.full(8, label))["status"] == "finite"
    assert nominal_mle(a, b, a.argmax(1))["status"] == "supremum_at_+inf"
    assert nominal_mle(a, b, a.argmin(1))["status"] == "supremum_at_-inf"
    assert nominal_mle(a, b, np.full(8, np.nan))["status"] == "no_response"
    f, g = ITEMS["flat"]
    assert nominal_mle(f, g, [2, np.nan])["status"] == certify_wle(f, g, [2, np.nan], 0.)["status"].replace("no_information", "nonidentifiable")
    assert nominal_mle([[0, 1, 1]], [[0, 0, 2]], [1])["status"] == "supremum_at_+inf"      # tied largest slopes


def test_relabelling_and_item_shifts_change_nothing():
    for (a, b, x, _), (c, d, y, _) in zip(rows("archived"), rows("relabelled")):
        p, q, s = nominal_mle(a, b, x), nominal_mle(c, d, y), nominal_mle(a + 7., b - 3., x)
        assert p["status"] == q["status"] == s["status"]
        np.testing.assert_allclose([q["theta"], s["theta"]], [p["theta"]] * 2, rtol=0, atol=1e-10)
        t = 0. if np.isnan(p["theta"]) else p["theta"]
        np.testing.assert_allclose(wle_objective(*_items(c, d, y)[:3], t), wle_objective(*_items(a, b, x)[:3], t), atol=1e-10)


def test_wle_check_accepts_only_the_unique_finite_domain_maximum():
    seen = {}
    for name in ITEMS:
        for a, b, x, r in rows(name):
            if np.isnan(r.wle):
                continue
            f, _, _ = wle_objective(*_items(a, b, x)[:3], r.wle)
            np.testing.assert_allclose(f[0], r.wle_value, rtol=1e-12)
            t = r.wle
            for _ in range(3):                                     # polish R's optimize() point
                _, g, h = wle_objective(*_items(a, b, x)[:3], t); t -= g[0] / h[0]
            assert abs(t - r.wle) < 1e-5
            rival = np.nanmax([r.second, r.edge]) >= r.wle_value - 1e-6
            q = certify_wle(a, b, x, t); seen.setdefault(q["status"], []).append(name)
            assert q["status"] == ("tied_or_unresolved" if rival else "certified"), (name, x, q, r)
            assert rival or q["location_error"] < 1e-8
    assert len(seen["certified"]) > 200 and "tied" in seen["tied_or_unresolved"]


def test_lower_mode_minimum_and_nonstationary_points_are_refused():
    a, b = ITEMS["near"]; par = _items(a, b, [0, 0])[:3]
    t = np.linspace(-6, 6, 1201); _, g, h = wle_objective(*par, t)
    roots = []
    for k in np.flatnonzero(np.diff(np.sign(g))):
        u = t[k]
        for _ in range(8):
            _, d, e = wle_objective(*par, u); u -= d[0] / e[0]
        roots.append((u, wle_objective(*par, u)))
    peaks = [(u, v[0][0]) for u, v in roots if v[2][0] < 0]; assert len(peaks) == 2
    status = {f: certify_wle(a, b, [0, 0], u)["status"] for u, f in peaks}
    assert status[max(status)] == "certified" and status[min(status)] == "higher_value"
    valley = [u for u, v in roots if v[2][0] > 0][0]
    assert certify_wle(a, b, [0, 0], valley)["status"] == "not_a_maximum"
    assert certify_wle(a, b, [0, 0], 1.)["status"] == "not_stationary"
    assert certify_wle(a, b, [0, 0], 6.)["status"] == certify_wle(a, b, [0, 0], np.nan)["status"] == "boundary"


def test_curvature_bounds_hold_numerically():
    a, b, k = _items(*ITEMS["archived"], np.arange(8) % 4)[:3]; D = np.ptp(a, axis=1); t = np.linspace(-6, 6, 4001)
    f, g, h = wle_objective(a, b, k, t)
    assert h.min() >= -(D ** 2).sum() / 4 - (D ** 2).max() / 4
    assert abs(np.gradient(h, t)).max() <= (D ** 3).sum() / (6 * 3 ** .5) + 3.93 * D.max() ** 3
    np.testing.assert_allclose(np.gradient(f, t)[1:-1], g[1:-1], atol=1e-4)
    np.testing.assert_allclose(np.gradient(g, t)[1:-1], h[1:-1], atol=1e-4)


@pytest.mark.parametrize("method", ["MLE", "WLE"])
def test_production_scores_are_unchanged_and_agree(method, monkeypatch):
    import mirt
    from core.irt_polytomous_methods import person_scores
    monkeypatch.setattr(mirt, "fit_mirt", lambda *a, **k: pytest.fail("Item recalibration is forbidden"))
    _, out, x, _ = archive("NRM"); table = diagnose(out, x, method); native = person_scores(out, x, method=method)
    pd.testing.assert_frame_equal(table[native.columns], native)
    scored = native["Yetenek (θ)"].notna()
    if method == "MLE":
        assert (table.existence[scored] == "finite").all() and scored[table.existence == "finite"].all()
        assert abs(table["Yetenek (θ)"] - table.exact_theta)[scored].max() < 1e-4
    else:
        assert (table.mode_check[scored] == "certified").all() and table.location_error[scored].max() < 1e-4


def test_mle_keeps_full_accuracy_when_information_vanishes():
    # T - sum E[a] cancels to rounding noise here; noise / information once moved theta by 3 and changed the class.
    f = pd.read_csv(HERE / "WEAK_ITEMS.csv"); ref = pd.read_csv(HERE / "WEAK_REFERENCE.csv").set_index("set")
    assert ref.information.min() < 1e-41
    for name, g in f.groupby("set"):
        q = nominal_mle(g[[f"a{i}" for i in range(4)]], g[[f"b{i}" for i in range(4)]], g.x); r = ref.loc[name]
        assert q["status"] == ("finite" if abs(r.theta) < 6 else "outside_bounds")
        assert abs(q["theta"] - r.theta) < 1e-12 and abs(q["SE"] / r.SE - 1) < 1e-12
    far = nominal_mle([[0, 5], [0, 5]], [[0, 1000], [0, -1000.7]], [1, 0])       # probabilities underflow
    assert far["status"] == "unresolved" and np.isnan(far["theta"])
