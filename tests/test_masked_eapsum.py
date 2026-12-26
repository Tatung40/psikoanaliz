"""Observed-form EAPsum: base-R enumeration, complete-data equivalence, mask condition, stability. No fitting."""
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd, pytest
from core.irt_masked_total import MODELS, STEPS, category_log_probabilities, masked_total_posterior, total_distribution
from core.irt_polytomous_methods import person_scores
from tests.test_polytomous_person_methods import archive

HERE = Path(__file__).resolve().parents[1] / "validation/masked_eapsum"


def items(fixture, model):
    f = pd.read_csv(HERE / "FIXTURE.csv").query("fixture==@fixture and model==@model")
    return f.a.to_numpy(), f[["b1", "b2", "b3"]].to_numpy(), np.full(len(f), 4)


@pytest.mark.parametrize("fixture", ["archived", "stress"])
@pytest.mark.parametrize("model", MODELS)
def test_every_mask_and_total_matches_base_R_enumeration(model, fixture):
    ref = pd.read_csv(HERE / "REFERENCE.csv").query("fixture==@fixture and model==@model")
    assert ref["mask"].nunique() == 31 and len(ref) == 271
    par = items(fixture, model)
    for m, r in ref.groupby("mask"):
        q = masked_total_posterior(model, *par, [(m >> j) & 1 for j in range(5)])
        for got, want in ((q["theta"], r.theta), (q["SD"], r.SD), (np.exp(q["log_mass"]), r["mass"])):
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("model", MODELS)
def test_production_masks_complete_rows_and_default_refusal(model, monkeypatch):
    import mirt
    monkeypatch.setattr(mirt, "fit_mirt", lambda *a, **k: pytest.fail("Item recalibration is forbidden"))
    _, out, x, _ = archive(model); x = x[:34].copy(); J = x.shape[1]
    native = person_scores(out, x, method="EAPsum")
    par = out.fit.model.parameters
    a = np.ones(J) if model == "PCM" else par["discrimination"]; b = par["thresholds" if model == "GRM" else "steps"]
    full = masked_total_posterior(model, a, b, np.full(J, 4), np.ones(J, bool)); total = x.sum(1).astype(int)
    np.testing.assert_allclose(full["theta"][total], native["Yetenek (θ)"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(full["SD"][total], native["SH (θ)"], rtol=0, atol=1e-9)
    y = x.copy(); y[0, 1] = y[1, [0, 2, 3]] = np.nan; y[2, 1:] = np.nan; y[3] = np.nan; before = y.copy()
    with pytest.raises(ValueError, match="eksiksiz"): person_scores(out, y, method="EAPsum")
    with pytest.raises(ValueError, match="eksiksiz"): person_scores(out, y, method="EAPsum", noninformative_mask_declared="yes")
    got = person_scores(out, y, method="EAPsum", noninformative_mask_declared=True, identifiers=[f"P{i}" for i in range(34)])
    np.testing.assert_array_equal(y, before)
    pd.testing.assert_frame_equal(got.iloc[4:].drop(columns="Birey"), native.iloc[4:].drop(columns="Birey"))
    for n in range(3):
        q = masked_total_posterior(model, a, b, np.full(J, 4), np.isfinite(y[n])); s = int(np.nansum(y[n]))
        assert got["Ham puan"][n] == s and got["Durum"][n] == "Hesaplandı; gözlenen form toplamına koşullu"
        np.testing.assert_allclose([got["Yetenek (θ)"][n], got["SH (θ)"][n]], [q["theta"][s], q["SD"][s]], rtol=0, atol=1e-9)
    assert got.loc[3, ["Yetenek (θ)", "SH (θ)", "Ham puan"]].isna().all() and "Yanıt yok" in got["Durum"][3]


def grid_patterns(model):
    """Independent pattern route on a trapezoid grid: likelihood of all 4^3 patterns of three items."""
    a, b, c = (v[:3] for v in items("archived", model)); t = np.linspace(-12, 12, 2401)
    p = [np.exp(v) for v in category_log_probabilities(model, a, b, c, t)]
    pat = np.array(list(product(range(4), repeat=3)))
    like = np.prod([p[j][:, pat[:, j]] for j in range(3)], axis=0) * np.exp(-t * t / 2)[:, None]
    return (a, b, c), t, pat, like


@pytest.mark.parametrize("model", MODELS)
def test_total_score_posterior_is_not_pattern_EAP_except_by_PCM_sufficiency(model):
    par, t, pat, like = grid_patterns(model); s = pat.sum(1)
    q = masked_total_posterior(model, *par, np.ones(3, bool)); mass = like.sum(0); eap = t @ like / mass
    var = t ** 2 @ like / mass - eap ** 2
    for v in range(10):
        k = s == v; w = mass[k] / mass[k].sum(); m = w @ eap[k]
        assert abs(m - q["theta"][v]) < 1e-9                                       # tower property
        assert abs(w @ var[k] + w @ (eap[k] - m) ** 2 - q["SD"][v] ** 2) < 1e-9    # total variance
    spread = max(np.ptp(eap[s == v]) for v in range(10))
    assert spread < 1e-9 if model == "PCM" else spread > 1e-2


def test_mask_probability_may_depend_on_the_observed_total_only():
    par, t, pat, like = grid_patterns("GPCM"); s = pat.sum(1)
    q = masked_total_posterior("GPCM", *par, np.ones(3, bool))
    def posterior_mean(c, v):
        w = like[:, s == v] @ c[s == v]; return t @ w / w.sum()
    by_total = .1 + .08 * s; by_item = .1 + .25 * pat[:, 0]     # both depend on observed responses only
    assert max(abs(posterior_mean(by_total, v) - q["theta"][v]) for v in range(10)) < 1e-9
    assert max(abs(posterior_mean(by_item, v) - q["theta"][v]) for v in range(10)) > 1e-2


def test_stability_long_forms_mixed_categories_and_refusals():
    t = np.array([-40., -8., 0., 8., 40.])
    for model in MODELS:
        n = 120; b = np.sort(np.random.default_rng(1).normal(size=(n, 4)), axis=1); c = np.r_[np.full(60, 5), np.full(60, 3)]
        logs = category_log_probabilities(model, np.ones(n), b, c, t)
        law = total_distribution([np.exp(v) for v in logs])
        assert law.shape == (5, 361) and (law >= 0).all() and np.allclose(law.sum(1), 1, rtol=0, atol=1e-12)
        q, r = (masked_total_posterior(model, np.ones(n), b, c, np.ones(n, bool), k) for k in STEPS)
        assert max(abs(q["theta"] - r["theta"]).max(), abs(q["SD"] - r["SD"]).max()) < 1e-10
        assert (np.diff(r["theta"]) > 0).all() and (r["SD"] > 0).all() and abs(np.exp(r["log_mass"]).sum() - 1) < 1e-12
    far = category_log_probabilities("GRM", [1.], [[0., 1e-9, 1.]], [4], [40.])[0]   # naive difference gives 0
    np.testing.assert_allclose(far[0, 1], np.log(1e-9) - 40, rtol=1e-9)
    with pytest.raises(ValueError): masked_total_posterior("GRM", [1.], [[1., 0.]], [3], [True])
    with pytest.raises(ValueError): masked_total_posterior("PCM", [1.], [[0., 1.]], [3], [False])
    with pytest.raises(ValueError): masked_total_posterior("NRM", [1.], [[0., 1.]], [3], [True])
