"""Exact 1PL-4PL person scores against validation/binary_modes/reference.R (base R)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core import irt_binary_modes as M
from core.irt_modal_completion import person_scores

HERE = Path(__file__).parents[1] / "validation/binary_modes"
ITEMS = pd.read_csv(HERE / "ITEMS.csv"); REF = pd.read_csv(HERE / "MODES.csv", dtype=dict(pattern=str)); SETS = list(ITEMS["set"].unique())


def case(name):
    import mirt.models as K
    from mirt.results.fit_result import FitResult
    p = ITEMS[ITEMS["set"] == name]; model = p.model.iloc[0]; ref = REF[REF["set"] == name].reset_index(drop=True)
    par = dict(difficulty=p.b.to_numpy(float)) | ({} if model == "1PL" else dict(discrimination=p.a.to_numpy(float)))
    par |= (dict(guessing=p.c.to_numpy(float)) if model in ("3PL", "4PL") else {}) | (dict(upper=p.d.to_numpy(float)) if model == "4PL" else {})
    obj = {"1PL": K.OneParameterLogistic, "2PL": K.TwoParameterLogistic, "3PL": K.ThreeParameterLogistic, "4PL": K.FourParameterLogistic}[model](n_items=6)
    obj.set_parameters(**par); obj._is_fitted = True
    fit = FitResult(model=obj, log_likelihood=-1., n_iterations=0, converged=True, standard_errors={}, aic=1., bic=1., n_observations=64, n_parameters=6)
    x = np.array([[np.nan if c == "-" else float(c) for c in q] for q in ref.pattern])
    return SimpleNamespace(model=model, n_items=6, n_categories=2, estimation="ML", fit=fit), x, ref


@pytest.mark.parametrize("name", SETS)
def test_every_shown_score_is_the_highest_maximum_found_by_r(name):
    out, x, ref = case(name)
    for method in ("MLE", "MAP", "WLE"):
        raw = person_scores(out, x, method=method); before = raw.copy(); new = M.verified(raw, out, x, method)
        pd.testing.assert_frame_equal(raw, before)
        t, se, r = new["Yetenek (θ)"].to_numpy(), new["SH (θ)"].to_numpy(), ref[method].to_numpy(float)
        shown = np.isfinite(t); inside = np.isfinite(r) & (abs(np.nan_to_num(r)) < 6 - 1e-4)
        assert not (shown & ~inside).any(), method                     # nothing is shown when the highest value is at the bound
        top = M.objective(M.chart(out), x, np.where(shown, t, 0.), method, 0)[0][0]
        assert (ref[method + "_value"] - top)[shown].max() < 1.1e-6 and abs(se / ref[method + "_SE"] - 1)[shown].max() < 5e-3, method
        refused = new.loc[inside & ~shown, "Durum"]                    # only ties and flat multi-modal objectives may be refused
        assert set(refused) <= {M.NOTES[M.TIED], M.NOTES[M.FLAT]} | set(raw.loc[refused.index, "Durum"]), method
        exact, sd, score, status = M.solve(M.chart(out), x, method); ok = status == M.FINITE
        assert abs(exact - r)[ok].max() < 1e-6 and abs(sd / ref[method + "_SE"] - 1)[ok].max() < 1e-6 and abs(score[ok]).max() < 1e-5
        assert set(status[inside & ~ok]) <= {M.TIED, M.FLAT}
        assert (ref[method + "_lead"][status == M.TIED] < 1.1e-6).all()  # refused as a tie only when R also finds two equal maxima
        if out.model in ("1PL", "2PL") and method != "WLE":
            assert ok[inside].all()                                    # strictly concave: always solved


def test_library_scores_were_wrong_and_correct_ones_are_kept_bit_for_bit():
    out, x, ref = case("floor_2PL"); raw = person_scores(out, x, method="MAP")
    assert (abs(raw["Yetenek (θ)"] - ref.MAP) > 1e-3).sum() > 40       # probability floor in a strictly concave problem
    out, x, ref = case("far_4PL"); raw = person_scores(out, x, method="WLE"); assert (abs(raw["Yetenek (θ)"] - ref.WLE) > 1).sum() > 5
    out, x, _ = case("mild_2PL")
    for method in ("MLE", "WLE"):
        raw = person_scores(out, x, method=method); pd.testing.assert_frame_equal(M.verified(raw, out, x, method), raw)


def test_ties_have_no_score():
    out, x, ref = case("steep_1PL"); status = M.solve(M.chart(out), x, "WLE")[3]; assert (status == M.TIED).sum() == 3


@pytest.mark.parametrize("name", ["far_4PL", "steep_3PLedge", "floor_2PL", "mild_1PL"])
def test_derivatives_and_registered_bounds(name):
    out, x, _ = case(name); items = M.chart(out); x = x[np.isfinite(x).all(1)]; h = 1e-5
    for method in ("MLE", "MAP", "WLE"):
        low, third = M._bounds(items, np.isfinite(x), method)
        for t in np.linspace(-5.9, 5.9, 25):
            at = lambda v: M.objective(items, x, np.full(len(x), v), method)[0]
            f, up, down = at(t), at(t + h), at(t - h)
            for k in (0, 1):
                scale = 1 + abs(f[k]) + abs(f[k + 1]); assert (abs((up[k] - down[k]) / (2 * h) - f[k + 1]) / scale).max() < 1e-6, (method, t, k)
            assert (-f[2] <= low + 1e-9).all() and (abs(up[2] - down[2]) / (2 * h) <= third * (1 + 1e-6) + 1e-4).all()


@pytest.mark.parametrize("name", SETS)
def test_posterior_moments_and_their_bound(name):
    out, x, ref = case(name); mean, sd, bound = M.posterior(M.chart(out), x)
    assert bound.max() < 1e-9 and abs(mean - ref.EAP).max() < 1e-10 and abs(sd - ref.SD).max() < 1e-10


def test_eap_table_refused_by_the_registered_check_is_recovered_under_its_own_name():
    from core.irt_binary_persons import binary_person_abilities
    out, x, ref = case("steep_2PL"); full = np.isfinite(x).all(1)
    with pytest.raises(ValueError, match="GH241/GH481"):
        binary_person_abilities(out, x[full])
    table = M.posterior_scores(out, x[full]); assert table["Yöntem"].str.contains("yamuk").all() and (table["Quadrature max fark"] < 1e-9).all()
    assert abs(table["Yetenek (θ)"].to_numpy() - ref.EAP[full]).max() < 1e-10
    with pytest.raises(ValueError):
        M.posterior_scores(out, x)                                     # missing responses keep their own path


def test_archived_masked_3pl_refusals_and_posterior():
    from core.irt_masked_univariate import observed_EAP
    from validation.irt_recovery import natural
    _, x, _, out = natural.solve("3pl_1000x10_8"); raw = person_scores(out, x, method="WLE"); gone = raw["Yetenek (θ)"].isna()
    new = M.verified(raw, out, x, "WLE"); assert gone.sum() == 3 and new.loc[gone, "Durum"].eq(M.DONE).all()
    pd.testing.assert_frame_equal(new[~gone], raw[~gone])
    grid = np.linspace(-6, 6, 4801); y = np.where(np.isfinite(x), x, np.nan)
    for i in np.flatnonzero(gone):
        f = M.objective(M.chart(out), np.repeat(y[i:i + 1], len(grid), 0), grid, "WLE", 0)[0][0]
        assert abs(grid[f.argmax()] - new["Yetenek (θ)"][i]) < 3e-3
    mean, sd, _ = M.posterior(M.chart(out), x); table = observed_EAP(out, x); assert abs(mean - table["Yetenek (θ)"]).max() < 2e-6 and abs(sd - table["SH (θ)"]).max() < 2e-6
