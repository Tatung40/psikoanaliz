"""Person modes of the ordinal models and RSM observed-form totals, against independent base R (validation/person_modes)."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from core import irt_person_modes as M
from core.irt_nominal_modes import certify_wle, nominal_mle, wle_objective

HERE = Path(__file__).resolve().parents[1] / "validation/person_modes"
ITEMS, REF = pd.read_csv(HERE / "FIXTURE.csv"), pd.read_csv(HERE / "MODES.csv").set_index("set")


def case(name):
    g = ITEMS[ITEMS.set == name]
    return g.model.iloc[0], g.a.to_numpy(), g[["b1", "b2", "b3"]].to_numpy(), g.C.to_numpy(), g.x.to_numpy()


def solve(name):
    model, a, b, C, x = case(name); lim = (-10., 10.) if model == "RSM" else (-6., 6.)
    return M.graded_mle(a, b, C, x, lim) if model == "GRM" else nominal_mle(*M.nominal_form(a, b, C), x, lim), lim


def test_mle_and_se_match_base_r_even_without_information():
    assert set(REF.model) == {"GRM", "PCM", "GPCM", "RSM"} and REF.SE.max() > 9e7      # information down to 1.2e-16
    for name, r in REF.iterrows():
        q, lim = solve(name)
        assert q["status"] == ("finite" if lim[0] < r.theta < lim[1] else "outside_bounds"), name
        assert abs(q["theta"] - r.theta) < 2e-12 * max(1, abs(r.theta)) and abs(q["SE"] / r.SE - 1) < 1e-11, name


def test_wle_check_accepts_only_the_global_maximum():
    rejected = 0
    for name, r in REF[REF.model != "GRM"].dropna().iterrows():
        model, a, b, C, x = case(name); lim = (-10., 10.) if model == "RSM" else (-6., 6.)
        A, B = M.nominal_form(a, b, C); q = M.certified_wle(A, B, x, lim)
        assert q["status"] == "certified" and q["location_error"] < 1e-8, (name, q)
        assert abs(q["theta"] - r.wle) < 1e-9 and abs(q["SE"] / r.wle_SE - 1) < 1e-9, name
        ok = ~np.isnan(x); f = lambda t: wle_objective(A[ok], B[ok], x[ok].astype(int), t)
        t = np.linspace(*lim, 4001); g = f(t)[1]
        for i in np.flatnonzero((g[:-1] > 0) & (g[1:] <= 0)):
            lo, hi = t[i], t[i + 1]
            for _ in range(60):
                mid = .5 * (lo + hi); lo, hi = (mid, hi) if f(mid)[1][0] > 0 else (lo, mid)
            if abs(lo - r.wle) > .1:                   # another maximum, stationary and concave, but lower
                rejected += 1; assert certify_wle(A, B, x, lo, lim)["status"] == "higher_value", name
    assert rejected == 14


@pytest.mark.parametrize("model", ["GRM", "PCM", "GPCM", "RSM"])
def test_existence_classes(model):
    _, a, b, C, x = case(f"{model}_regular6"); run = lambda v: (M.graded_mle(a, b, C, v) if model == "GRM" else nominal_mle(*M.nominal_form(a, b, C), v))["status"]
    one = np.full(len(C), np.nan)
    assert run(one) == "no_response" and run(0 * C) == "supremum_at_-inf" and run(C - 1) == "supremum_at_+inf"
    for j, c in enumerate(C):                          # a single response: finite iff it is an interior category
        for k in range(c):
            v = one.copy(); v[j] = k
            assert run(v) == ("supremum_at_-inf" if k == 0 else "supremum_at_+inf" if k == c - 1 else run(v)) and (0 < k < c - 1) == (run(v) in ("finite", "outside_bounds"))


def rsm_fit(sigma):
    delta, tau = np.array([-1.5, -.25, .5, 2]), np.array([-1.25, .25, 1])
    t = pd.read_csv(HERE / "TOTALS.csv"); t = t[t.sigma == sigma]; x = np.full((len(t), 4), np.nan)
    for i, (m, s) in enumerate(zip(t["mask"], t.total)):
        for j in range(4):
            if m >> j & 1:
                x[i, j] = min(s, 3); s -= x[i, j]
    return dict(model="RSM", converged=True, sd=sigma, steps=delta[:, None] + tau, delta=delta, tau=tau, C=4, x=x, obs=~np.isnan(x)), t


@pytest.mark.parametrize("sigma", [.4, 1.7, 3.])
def test_rsm_observed_form_total_keeps_the_free_sigma_scale(sigma):
    from core.irt_rsm_person_methods import person_scores
    f, ref = rsm_fit(sigma)
    with pytest.raises(ValueError, match="doğrulanmadı"):
        person_scores(f, method="EAPsum")              # the protected default refusal stays
    q = person_scores(f, method="EAPsum", noninformative_mask_declared=True)
    assert abs(q["Yetenek (θ)"].to_numpy() - ref.theta.to_numpy()).max() < 1e-10 and abs(q["SH (θ)"].to_numpy() - ref.SD.to_numpy()).max() < 1e-10


def test_diagnosis_adds_columns_and_changes_no_score():
    f, _ = rsm_fit(1.7); x = f["x"]
    from core.irt_rsm_person_methods import person_scores
    people = person_scores(f, method="MLE"); q = M.attach(people, f, x, "MLE")
    pd.testing.assert_frame_equal(q[people.columns], people)
    scored = q["Yetenek (θ)"].notna()
    assert scored.sum() > 20 and (q.loc[scored, "MLE sınıfı"] == "Sonlu ve tek").all() and abs(q["Yetenek (θ)"] - q["MLE θ (sınırsız)"])[scored].max() < 1e-4
    assert q.loc[~scored, "MLE sınıfı"].isin(["Sonlu MLE yok (−∞)", "Sonlu MLE yok (+∞)"]).all()


@pytest.mark.parametrize("model", ["PCM", "GRM"])
def test_default_scores_have_no_false_maximum_on_all_1024_patterns(model):
    """The library floors category probabilities at 1e-10: 230 MLE, 251 WLE and 31 MAP rows of the PCM set were once wrong by up to 2.8."""
    import mirt.models as K
    from mirt.results.fit_result import FitResult
    from core.irt_polytomous_modal_completion import person_scores
    steps = np.array([-4.5] * 3 + [4.5] * 2)[:, None] + [-.5, .25, .75]
    obj = (K.PartialCreditModel if model == "PCM" else K.GradedResponseModel)(n_items=5, n_categories=4)
    obj.set_parameters(**(dict(steps=steps) if model == "PCM" else dict(thresholds=steps, discrimination=np.ones(5)))); obj._is_fitted = True
    source = SimpleNamespace(model=model, n_items=5, fit=FitResult(model=obj, log_likelihood=-1., n_iterations=0, converged=True, standard_errors={},
                                                                aic=1., bic=1., n_observations=1024, n_parameters=15))
    ref = pd.read_csv(HERE / "PATTERNS.csv", dtype=dict(pattern=str)); ref = ref[ref.model == model]
    x = np.array([[float(c) for c in p] for p in ref.pattern])
    for method in ("MLE", "MAP", "WLE"):
        raw = person_scores(source, x, method=method); t, r = raw["Yetenek (θ)"].to_numpy(), ref[method.lower()].to_numpy()
        inside = np.isfinite(r) & (abs(np.nan_to_num(r)) < 6 - 1e-4)
        assert np.array_equal(np.isfinite(t), inside), (method, np.flatnonzero(np.isfinite(t) != inside)[:5])
        assert abs(t - r)[inside].max() < 1e-5 and np.isfinite(raw["SH (θ)"].to_numpy()[inside]).all(), method
        q = M.attach(raw, source, x, method); exact = q.iloc[:, len(raw.columns) + 1].to_numpy()
        pd.testing.assert_frame_equal(q[raw.columns], raw)
        assert np.isfinite(exact[inside]).all() and abs(exact - r)[inside].max() < 1e-6 and not (q.iloc[:, len(raw.columns)] == M.DIFFERS).any(), method
    wrong = M.attach(raw.assign(**{"Yetenek (θ)": ref["map"].to_numpy() + 1.}), source, x, "MAP")
    assert (wrong["MAP denetimi"] == M.DIFFERS).all()
