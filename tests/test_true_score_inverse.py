"""Deterministic inversion checks. Decimal references use the actual binary64 inputs."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from core.equating_irt import Item, true_score
from core.irt_equating import true_score_equating


def reference(params, target, count, score, D):
    """Independent algebraic log odds for identical X items and a distinct Y form."""
    with localcontext() as ctx:
        ctx.prec = 90
        d = Decimal.from_float(D)
        a, b, c, u = map(Decimal.from_float, params)
        p = Decimal(score) / count
        theta = b + ((p - c) / (u - p)).ln() / (d * a)
        value = Decimal(0)
        for row in target:
            a, b, c, u = map(Decimal.from_float, row)
            value += c + (u - c) / (1 + (-d * a * (theta - b)).exp())
        return float(theta), float(value)


@pytest.mark.parametrize("params", [
    (.1, .021, .1, .500001),
    (.1, -.021, .499999, .9),
    (.1, 0., .1, np.nextafter(.5, 1.).item()),
    (.1, 0., np.nextafter(.5, 0.).item(), .9),
    (1e-22, 87., 0., 1.),
    (1e-9, 0., .2, .99),
    (.001, -98., .499999999999, .500000000004),
])
def test_4pl_inverse_against_90_digit_reference(params):
    x = [Item("4pl", params, str(i)) for i in range(2)]
    # Avoid a saturated Y curve that would hide a wrong X root.
    a = params[0]
    rows = [(a / 20, 7., .1, .9), (a / 10, -4., 0., .7)]
    y = [Item("4pl", row) for row in rows]
    with np.errstate(all="raise"):
        actual, identity = true_score(x, y), true_score(x, x)
    theta, expected = reference(params, rows, 2, 1, 1.7)
    assert abs(theta) > 60
    assert actual["theta"][1] == pytest.approx(theta, abs=1e-14, rel=1e-15)
    assert actual["y_equivalent"][1] == pytest.approx(expected, abs=1e-14)
    assert identity["y_equivalent"][1] == pytest.approx(1., abs=1e-14)
    for result in (actual, identity):
        for name in ("theta", "y_equivalent"):
            assert np.isnan(result[name][[0, 2]]).all()


@pytest.mark.parametrize("kind, params, middle, expected", [
    ("drm", [1., 81., 0.], 1, 81.),
    ("drm", [.35, -81., 0.], 1, -81.),
    ("grm", [.1, 80., 82.], 2, 81.),
    ("gpcm", [1., -78., -80.], 2, -79.),
    ("gpcm", [1e-22, 70., 72.], 2, 71.),
    ("rsm", [1., -84., 2.], 2, -83.),
])
def test_ordered_item_symmetry_and_endpoints(kind, params, middle, expected):
    x = [Item(kind, params)] * 2
    t = true_score(x, x)
    assert t["theta"][middle] == pytest.approx(expected, abs=1e-12)
    assert np.isnan(t["theta"][[0, -1]]).all()
    assert (np.diff(t["theta"][1:-1]) > 0).all()
    np.testing.assert_allclose(t["y_equivalent"], t["score"], atol=1e-12, rtol=0)


def test_mixed_and_published_3pl_route():
    mixed = [Item("drm", [1., 95., .1]), Item("gpcm", [1.25, 93., 97.])]
    t = true_score(mixed, mixed)
    assert (t["theta"][1:-1] > 60).all()
    np.testing.assert_allclose(t["y_equivalent"], t["score"], atol=1e-12, rtol=0)
    p = (.1, 0., .499999, 1.)
    theta, _ = reference(p, [p, p], 2, 1, 1.7)
    x = [p[:3]] * 2
    t = true_score_equating(x, x)
    assert t["theta"][1] == pytest.approx(theta, abs=1e-14, rel=1e-15)
    assert theta < -60
    np.testing.assert_allclose(t["y_equivalent"], [0., 1., 2.], rtol=0, atol=1e-14)


def test_rounded_plateau_does_not_choose_arbitrary_endpoint():
    # Both item tails underflow throughout the old interval. By symmetry
    # their exact crossing is 40. A nonidentical target makes it observable.
    x = [Item("drm", [1., b, 0.]) for b in (-960., 1040.)]
    t = true_score(x, [Item("drm", [1., 40., 0.])])
    assert t["theta"][1] == pytest.approx(40., abs=1e-12)
    assert t["y_equivalent"][1] == pytest.approx(.5, abs=1e-12)


def test_domain_refusals_and_legacy_proportional_rule():
    for c, u in [(.5, .9), (.1, .5), (.6, .7)]:
        x = [Item("4pl", [1., 0., c, u])] * 2
        t = true_score(x, x)
        assert np.isnan(t["theta"]).all() and np.isnan(t["y_equivalent"]).all()
    d = [Item("drm", [1., 0., .5])] * 2
    t = true_score(d, [Item("drm", [1., 0., .3])])
    assert np.isnan(t["theta"]).all()
    np.testing.assert_array_equal(t["y_equivalent"], [0., .3, 1.])
    for D in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError):
            true_score(d, d, D)
    with pytest.raises(ValueError, match="NRM"):
        true_score(d, [Item("nrm", [0., 1., 0., 1.])])
    with pytest.raises(ValueError, match="Mixed"):
        true_score(x, d)
    with pytest.raises(ValueError, match="representable"):
        true_score([Item("4pl", [1e-315, 0., .1, .8])] * 2, x)
    with pytest.raises(ValueError, match="round trip"):
        true_score([Item("4pl", [1., 1e20, .1, .8])] * 2, x)


def test_uploaded_4pl_keeps_only_attainable_rows():
    import pandas as pd
    from ui.equating_view import direct_compute

    frame = pd.DataFrame(
        [(f, i, .1, .021, .1, .500001) for f in "XY" for i in ("i1", "i2")],
        columns=["form", "item", "a", "b", "c", "d"],
    )
    result = direct_compute((frame,), "4PL", True, "mean/mean", False, "true")
    table = result["tables"]["Gerçek puan eşitleme"]
    assert list(table["x_puanı"]) == [1]
    assert list(table["y_eşdeğeri"]) == [1.]
    assert table["theta"].iat[0] == pytest.approx(75.898763682713906, abs=1e-12)
    with pytest.raises(ValueError, match="No attainable integer"):
        direct_compute((frame.assign(d=.5),), "4PL", True, "mean/mean", False, "true")
