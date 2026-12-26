"""Deterministic extension checks, separate from the archived decisions."""
import io
import numpy as np
import pandas as pd
import pytest
from core import rater_reliability as rr


def wide(x):
    f = pd.DataFrame(x, columns=[f"r{i}" for i in range(np.shape(x)[1])])
    f.insert(0, "id", [f"u{i}" for i in range(len(f))])
    return rr.from_wide(f, "id", list(f.columns[1:]))


def pairs(t):
    return wide(np.repeat(np.indices(np.shape(t)).reshape(2, -1).T, np.ravel(t), axis=0))


def test_mcnemar():
    assert rr.compute("mcnemar", pairs([[20, 3], [3, 15]])) == dict(chi2=0., df=1, p=1.)
    with pytest.raises(rr.RaterDataError):
        rr.compute("mcnemar", pairs([[12, 0], [0, 9]]))


def test_icc():
    d = pairs([[12, 0], [0, 9]])
    for key in (m for m in rr.METHODS if m.startswith("icc_")):
        r = rr.run(key, d)["shown"]
        assert r["estimate"] == 1 and not {"F", "p", "ci95"}.intersection(r)
        for x in (np.ones((6, 2)), [[1, 2], [3, 4]]):
            assert not rr.applicable(key, wide(x))[0]
    x = wide([[i, i+1] for i in range(6)])
    assert rr.compute("icc_2_1", x)["estimate"] == pytest.approx(7/8)
    assert "F" in rr.compute("icc_1_1", x)


def test_isolation():
    from ui.rater_reliability_view import _run_selected
    d = wide([[1, 1], [2, 2], [2, 2]])
    done, failed = _run_selected(["mcnemar", "percent_agreement"], d)
    assert failed["mcnemar"] and done["percent_agreement"]["shown"]["estimate"] == 1
    assert not rr.applicable("kripp_nominal", wide([[1, 1], [1, 1], [2, None]]))[0]


def test_csv():
    from ui.rater_reliability_view import _csv
    frame = pd.DataFrame({"=title": ["=1+1", " +1", "-1", "\t@cmd"], "n": [-3]*4})
    raw = _csv(frame)
    result = pd.read_csv(io.BytesIO(raw))
    assert raw.startswith(b"\xef\xbb\xbf") and result.columns[0].startswith("'")
    assert result.iloc[:, 0].str.startswith("'").all() and result.n.eq(-3).all()
    assert frame.iloc[0, 0] == "=1+1"


def test_single_facet():
    from core.generalizability_advanced import d_study
    a = dict(settings={"design": "p x r"}, counts={"p": 25, "r": 3},
             status="LIBRARY TESTED", variance=pd.DataFrame(
                 {"coefficient_variance": [1, .25, .5]}, index=["p", "r", "p:r"]))
    frame = d_study(a, {"p": [25], "r": [1, 3]})
    np.testing.assert_allclose(frame["rho^2"], [1/1.5, 1/(1+.5/3)])
    np.testing.assert_allclose(frame["phi^2"], [1/1.75, 1/1.25])
    for bad in (0, False, 1.5, 101):
        with pytest.raises(ValueError):
            d_study(a, {"p": [25], "r": [bad]})


def test_cut_adjusts_distance_only():
    from core.generalizability_advanced import phi_cut
    assert phi_cut(1, .25, 3, 3) == .8
    assert phi_cut(1, .25, 3, 3, .25) == .75
    for x in (1, 2, -1, float("nan")):
        with pytest.raises(ValueError):
            phi_cut(1, .25, 3, 3, x)


def test_unreleased_linearizations():
    from core import rater_uncertainty as u
    for method in u.METHODS:
        data = wide([[1,2],[3,2],[3,3],[4,4],[4,4],[4,2]])
        result = rr.run(method, data)
        assert result["result"]["se"] > 0 and len(result["result"]["ci95"]) == 2
        assert not {"se","ci95"}.intersection(result["shown"])
    assert u.for_data("kripp_interval", wide([[1,2],[None,2],[None,1]])) is None
    assert u.for_data("percent_agreement", wide([[2,2],[1,1]])) is None
