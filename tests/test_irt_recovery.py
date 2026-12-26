"""General masked polytomous ML, newly opened binary cases, 3PL ML boundary points and modal score completion."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import irt_masked_univariate as masked
from core import irt_observed_binary as binary
from core import irt_observed_polytomous as poly
from core import irt_polytomous_methods as native_scores
from core import irt_polytomous_modal_completion as completion
from core.irt_joint_newton import NotSolved, ascend
from validation.integrated_irt.check import sim
from validation.irt_recovery.cases import CASES, ordinal, solve

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / "validation/irt_recovery/R_REFERENCE.json").read_text())
S = poly.SETTINGS


def quadratic(H, center, shift=0.):
    H, center = np.asarray(H, float), np.asarray(center, float)
    def f(v, information):
        d = v - center
        value = shift - .5 * d @ H @ d
        return (value, -H @ d, H) if information else (value, -H @ d)
    return f


def test_newton_interior_rounding_boundary_and_face():
    H = [[4., 1.], [1., 3.]]
    wide = np.array([-9., -9.]), np.array([9., 9.])
    v, _, active = ascend(quadratic(H, [.3, -.2]), [2., 2.], 1, *wide)
    assert np.allclose(v, [.3, -.2], atol=1e-9) and not active.any()
    v, _, _ = ascend(quadratic(H, [.3, -.2], shift=-1e9), [.3 + 1e-7, -.2], 1, *wide)      # objective cannot resolve the step
    assert np.allclose(v, [.3, -.2], atol=1e-9)
    with pytest.raises(NotSolved) as error:
        ascend(quadratic(H, [12., 0.]), [2., 2.], 1, *wide)
    assert error.value.code == "BOUNDARY" and error.value.index == (0,)
    v, _, active = ascend(quadratic(np.eye(2), [-1., .5]), [1., 1.], 1, np.zeros(2), wide[1], closed=[True, False])
    assert v[0] == 0 and abs(v[1] - .5) < 1e-9 and active.tolist() == [True, False]
    saddle = lambda v, information: ((v[0] ** 2 - v[0] ** 4, np.array([2 * v[0] - 4 * v[0] ** 3]), np.array([[12 * v[0] ** 2 - 2]]))
                                     if information else (v[0] ** 2 - v[0] ** 4, np.array([2 * v[0] - 4 * v[0] ** 3])))
    assert ascend(saddle, [.1], 1, np.array([-9.]), np.array([9.]))[0][0] == pytest.approx(.5 ** .5)


@pytest.mark.parametrize("model,C", [("GRM", 3), ("GRM", 5), ("GPCM", 3), ("PCM", 5), ("NRM", 4)])
def test_value_score_and_information_agree(model, C):
    e = poly.Engine(ordinal(model, 80, 4, C, 7, .2), model, C)
    row = {"NRM": np.r_[np.linspace(.4, 1.2, C - 1), np.linspace(-.3, .3, C - 1)], "PCM": np.linspace(-1, 1, C - 1)}.get(
        model, np.r_[1.2, np.linspace(-1, 1, C - 1)])
    v = np.tile(row, 4)
    f, g, I = e(v, True)
    assert e(v)[0] == pytest.approx(f, abs=1e-10) and np.allclose(e(v)[1], g, atol=1e-10)
    for i, u in enumerate(np.eye(len(v)) * 1e-5):
        assert (e(v + u)[0] - e(v - u)[0]) / 2e-5 == pytest.approx(g[i], abs=1e-6)
        assert np.allclose((e(v - u)[1] - e(v + u)[1]) / 2e-5, I[i], atol=1e-4)


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_against_independent_r(name):
    model, x, items, out = solve(name)
    r = masked.curvature(out, x, items)
    first = next(iter(r["tables"].values()))
    ref = REFERENCE[name]
    assert np.max(abs(first["Kestirim"] - np.array(ref["parameters"]))) <= 1e-6
    assert r["metadata"]["Amaç"] == pytest.approx(ref["objective"], abs=1e-7)
    if ref["boundary"]:
        assert set(r["tables"]) == {"Madde_Kestirimleri"} and np.flatnonzero(first["Kestirim"] == 0).tolist() == ref["boundary"]
        assert r["metadata"]["Belirsizlik"] == "WITHHELD"
    else:
        assert np.allclose(first.iloc[:, 2], ref["SE"], rtol=1e-6)


def test_archived_failures_stay_and_new_solver_separates_them():
    rows = [line.split("\t")[0] for line in (ROOT / "validation/poly_recovery/outcomes.tsv").read_text().splitlines()]
    from validation.poly_recovery.native import data
    items = list("ABCDEFGH")
    assert rows[9] == "STATIONARITY" and rows[82] == "WALL"
    assert dict(poly.fit_numeric(data(2, 2, 9)[1], "GRM", 4, items).numeric_review[1])["score"] <= 1e-9
    with pytest.raises(ValueError, match="İç nokta çözümü yok.*Madde: A$"):
        poly.fit_numeric(data(2, 2, 82)[1], "GRM", 4, items)


def test_masked_route_scores_and_binding():
    x = ordinal("GRM", 350, 12, 5, 1, .15)
    x[0] = np.nan
    items = [f"I{j}" for j in range(12)]
    out = masked.fit_partial(x, model="GRM", n_categories=5, items=items, **S)
    eap = masked.observed_EAP(out, x)
    assert np.isnan(eap["Yetenek (θ)"][0]) and eap["Yetenek (θ)"][1:].notna().all()
    for method in ("MAP", "MLE"):
        old, new = (m.person_scores(out, x, method=method) for m in (native_scores, completion))
        same = old["Yetenek (θ)"].notna()
        assert old[same].equals(new[same]) and new["Yetenek (θ)"].notna().sum() > same.sum()
        assert not new["Durum"].str.startswith("Durağanlık").any()
    for bad in (dict(x=x[::-1]), dict(items=items[::-1])):
        with pytest.raises(ValueError):
            masked.curvature(out, bad.get("x", x), bad.get("items", items))
    out.fit.log_likelihood -= 1
    with pytest.raises(ValueError):
        masked.observed_EAP(out, x)


def test_refusals():
    x = ordinal("GPCM", 200, 5, 4, 3, .1)
    items = list("ABCDE")
    empty = x.copy(); empty[empty[:, 2] == 3, 2] = 2
    with pytest.raises(ValueError, match="C=3"):
        poly.fit_numeric(empty, "GPCM", 4, items)
    for args in ((x, "GPCM", 4, list("AACDE")), (x + .5, "GPCM", 4, items), (x[:20], "GPCM", 4, items), (x, "RSM", 4, items)):
        with pytest.raises(ValueError):
            poly.fit_numeric(*args)
    for settings, estimation in ((masked.SETTINGS, "ML"), (S, "MAP")):
        with pytest.raises(ValueError):
            masked.resolve("GPCM", False, estimation, x.shape, settings, 4)


def test_rounding_refusal_is_fixed_without_touching_successful_paths():
    x = pd.read_csv(ROOT / "tests/fixtures/irt_b10/data_irt2pl_ok.csv")
    out = binary.fit_numeric(x, "2PL", "MAP", list(x))
    assert dict(out.numeric_review[1])["score"] <= 1e-9
    assert binary.fit_numeric(sim(300, 8, 2, "r", 1), "2PL", "ML", list("ABCDEFGH")).fit.converged
