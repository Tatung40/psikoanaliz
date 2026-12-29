"""Regression tests for the independent linking and equating audit. Reference values are recomputed or stated in the test."""
import numpy as np
import pandas as pd
import pytest

from core import equating_ctt as C, equating_irt as I, equating_kernel as K
from reports import equating_report as report
from ui import equating_view as view


@pytest.mark.parametrize("A,B,items", [
    (.6, 3., [[.8, -1.2, -1., -.1], [1.5, -1.5, -1.6, -1.4], [1.3, -.7, .5, -.3]]),
    (1.2, 5., [[1.1, -2.8, -1.5, -2.1], [1.2, -.9, 1.3, 1.2], [1.7, -.8, 2.1, 2.5]]),
])
def test_haebara_leaves_a_degenerate_local_minimum(A, B, items):
    """Exact solution (criterion 0). The registered start alone ended at A < .01 and reported convergence."""
    x = [I.Item("gpcm", p, f"i{j}") for j, p in enumerate(items)]
    fit = I.characteristic_curve(x, [i.to_base(A, B) for i in x], view.THETA, view.WEIGHTS, method="haebara")
    assert (fit["A"], fit["B"]) == pytest.approx((A, B), abs=1e-8) and fit["criterion"] < 1e-15


def test_moment_starts_follow_the_transformation_of_every_family():
    models = {"drm": [[1.2, -.4, .1], [.8, .9, .2]], "gpcm": [[1., -1., .5], [1.4, .2, 1.]], "grm": [[1., -1., .5], [1.4, .2, 1.]],
              "nrm": [[0., .6, 1.5, 0., .3, -.4], [0., 1.1, .4, 0., -.7, .2]]}
    for model, items in models.items():
        x = [I.Item(model, p, f"i{j}") for j, p in enumerate(items)]
        for B, A in I._moment_starts(x, [i.to_base(1.3, -.7) for i in x], None):
            assert (A, B) == pytest.approx((1.3, -.7), abs=1e-12)


def _concentrated():
    r, s = np.zeros(51), np.zeros(51)
    r[38:49] = [1, 3, 9, 25, 60, 90, 60, 25, 9, 3, 1]
    s[36:47] = [2, 5, 9, 25, 60, 90, 60, 25, 9, 4, 1]
    return dict(r=r / r.sum(), s=s / s.sum(), N=int(r.sum()), M=int(s.sum()))


TAIL_SCORES = [0, 10, 20, 30]
TAIL_REFERENCE = [-1.6467396439680965, 8.2499655986737177, 18.14507565575627, 28.032858486847855]


def test_kernel_tail_solver_at_fixed_bandwidths():
    """Probabilities down to e^-3124. The search bound (-1000) used to be reported as an equated score.

    References: root of log G(y) = log F(x) from the definition of the continuized distributions with 500 digits (mpmath),
    for the two bandwidths below.
    """
    c = _concentrated(); x = np.arange(51.); hx, hy = 0.5132399806761586, 0.5047173083899815
    y = K._equivalent(x, (c["r"], x, hx, *K.moments(c["r"], x, c["N"])), (c["s"], x, hy, *K.moments(c["s"], x, c["M"])), "gaussian")
    np.testing.assert_allclose(y[TAIL_SCORES], TAIL_REFERENCE, rtol=0, atol=1e-9)


def test_kernel_equating_returns_finite_ordered_tails():
    """The bandwidth is the minimum of a flat penalty, so rounding moves it by about 3e-8 between processors. The slope
    dy/dh reaches 67 in these tails, which moves the score by a few 1e-6. The solver itself is tested above at 1e-9."""
    y = K.kernel_equate("EG", **_concentrated())["eqYx"]
    assert np.all(np.diff(y) > 0) and y.min() > -5 and y.max() < 55
    np.testing.assert_allclose(y[TAIL_SCORES], TAIL_REFERENCE, rtol=0, atol=1e-4)


def test_uniform_kernel_refuses_scores_without_a_unique_equivalent():
    with pytest.raises(ValueError, match="tek bir eşdeğeri yoktur"):
        K.kernel_equate("EG", kernel="uniform", **_concentrated())


@pytest.mark.parametrize("method", ["tucker", "levine", "nominal weights"])
def test_neat_mean_equating_uses_the_range_ratio_like_the_other_designs(method):
    """With the X group alone as target the synthetic mean of X is the observed mean (checked against R equate 2.0.9)."""
    rng = np.random.default_rng(3)
    p = pd.DataFrame(dict(group="P", total=rng.integers(5, 36, 200), anchor=0))
    q = pd.DataFrame(dict(group="Q", total=rng.integers(3, 22, 200), anchor=0))
    p.anchor, q.anchor = p.total // 5 + rng.integers(0, 2, 200), q.total // 3 + rng.integers(0, 2, 200)
    result = view.ctt_compute(pd.concat([p, q]), "NEAT", "mean", method, 1., None, 40, 25, 8, internal=False)
    y = result["tables"]["Puan dönüşüm tablosu"]["y_eşdeğeri"].to_numpy()
    np.testing.assert_allclose(np.diff(y), 25 / 40, rtol=1e-12)
    tx, ty = C.bifreq(p.total, p.anchor, 40, 8), C.bifreq(q.total, q.anchor, 25, 8)
    mean = C.neat(tx, ty, "mean", method, w1=1., internal=False)["synthetic"]
    assert mean["mean_x"] == pytest.approx(p.total.mean()) and np.interp(p.total.mean(), np.arange(41), y) == pytest.approx(mean["mean_y"])
    assert any("puan aralıkları oranıdır" in w for w in result["warnings"])


def test_neat_mean_equal_ranges_is_unchanged():
    d = pd.read_csv(view.FIX / "ctt_neat.csv")
    P, Q = d[d.group == "P"], d[d.group == "Q"]
    tx, ty = C.bifreq(P.total, P.anchor, 20, 8), C.bifreq(Q.total, Q.anchor, 20, 8)
    for method in ("tucker", "levine", "nominal weights", "chained"):
        expected = C.neat(tx, ty, "mean", method, w1=.5, internal=False)["yx"]
        assert np.array_equal(view.neat_mean(tx, ty, method, .5, False)["yx"], expected)


def test_exports_use_one_term_for_linking():
    old = {"Bağlantılama yöntemi": "haebara", "Durum": ["x; bağlantılama haebara", 1.5]}
    assert report.terms(old) == {"Bağlama yöntemi": "haebara", "Durum": ["x; bağlama haebara", 1.5]}


def test_refusals_keep_their_english_text_and_the_turkish_term():
    from ui.i18n import translate
    text = "Bağlantılama durağanlık/pozitif bilgi/kararlılık kapısı geçmedi."
    assert "Bağlantılama" not in report.terms(translate(text, "tr"))
    assert not set("çğışÇĞİŞ") & set(report.terms(translate(text, "en")))


FORM = "form,item,a,b,c\nX,1,1,0,.2\nX,2,1.2,.5,.2\nY,1,1,0,.2\nY,2,1.1,.4,.2\n"
GRM = "form,item,ncat,a,b1,b2\nX,1,3,1,-1,1\nX,2,3,1.2,0,1\nY,1,3,1,-1,1\nY,2,3,1.1,0,1\n"


@pytest.mark.parametrize("model,table,turkish,english", [
    ("3PL", FORM.replace(".2\nX,2", "\nX,2"), "3PL modeli için “c” sütunu eksik", "For the 3PL model, column “c” is missing"),
    ("3PL", FORM.replace("X,2", "X,1"), "aynı madde kimliği birden çok kez", "occurs more than once"),
    ("3PL", FORM.replace("form,", "group,"), "“form” sütunu eksik", "Column “form” is missing"),
    ("3PL", FORM.replace("Y,", "Z,"), "tam olarak şu değerleri", "must contain exactly these values: X, Y"),
    ("3PL", "form,item,a,b,c\nX,1,1\n", "satır uzunlukları geçersiz", "row lengths are invalid"),
    ("2PL", FORM, "2PL modelinde “c” değeri 0", "In the 2PL model, “c” must be 0"),
    ("GRM", GRM.replace("X,1,3", "X,1,4"), "“ncat” değeri", "does not match the number of thresholds"),
    ("GRM", GRM.replace("b2", "b3"), "kesintisiz", "without gaps"),
])
def test_upload_refusals_are_sentences_in_both_languages(model, table, turkish, english):
    from core import equating_inputs as inputs
    from ui.i18n import translate
    with pytest.raises(ValueError) as error:
        inputs._forms(inputs._csv(table.encode()), model)
    assert turkish in translate(str(error.value), "tr") and english in translate(str(error.value), "en")


def test_engine_refusals_have_a_turkish_text():
    from ui.i18n import translate
    assert translate("Disconnected anchor network", "tr") == "Formlar ortak maddelerle birbirine bağlı değil"
    assert translate("Disconnected anchor network", "en") == "Disconnected anchor network"


def test_counterbalanced_mean_with_unequal_ranges_states_its_slope():
    rng = np.random.default_rng(5)
    d = pd.DataFrame(dict(group=np.repeat([1, 2], 60), x=rng.integers(0, 26, 120), y=rng.integers(0, 19, 120)))
    result = view.ctt_compute(d, "CB", "mean", None, None, None, 25, 18, None)
    np.testing.assert_allclose(np.diff(result["tables"]["Puan dönüşüm tablosu"]["y_eşdeğeri"]), 18 / 25, rtol=1e-12)
    assert any("puan aralıkları oranıdır" in w for w in result["warnings"])
