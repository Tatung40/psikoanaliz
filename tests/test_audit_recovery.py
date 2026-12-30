"""Adversarial regressions of the independent IRT audit of a267328a against 40-digit references (validation/irt_audit_recovery)."""
import io
import json
import re
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]; HERE = ROOT / "validation/irt_audit_recovery"
from validation.irt_audit_recovery import cases

TABLE = pd.read_csv(HERE / "REFERENCE.csv")
REFERENCE = TABLE.set_index(["case", "quantity"]).value


def model_of(name, items):
    import mirt.models as K
    p = np.array(items, float); J = len(p)
    if name in ("Rasch", "2PL", "3PL", "4PL"):
        obj = {"Rasch": K.OneParameterLogistic, "2PL": K.TwoParameterLogistic, "3PL": K.ThreeParameterLogistic, "4PL": K.FourParameterLogistic}[name](J)
        q = dict(difficulty=p[:, 0]) if name == "Rasch" else dict(discrimination=p[:, 0], difficulty=p[:, 1])
        if name in ("3PL", "4PL"): q["guessing"] = p[:, 2]
        if name == "4PL": q["upper"] = p[:, 3]
    elif name == "NRM":
        from mirt.models.polytomous import NominalResponseModel
        obj = NominalResponseModel(J, 4); q = dict(slopes=p[:, :4], intercepts=p[:, 4:])
    else:
        obj = {"GRM": K.GradedResponseModel, "PCM": K.PartialCreditModel, "GPCM": K.GeneralizedPartialCredit}[name](J, 4)
        q = {"thresholds" if name == "GRM" else "steps": p[:, 1:]}
        if name != "PCM": q["discrimination"] = p[:, 0]
    obj.set_parameters(**q); obj._is_fitted = True; return obj


def outcome_of(name, items):
    from mirt.results.fit_result import FitResult
    obj = model_of(name, items); J = len(items)
    fit = FitResult(model=obj, log_likelihood=-1., n_iterations=0, converged=True, standard_errors={}, aic=1., bic=1., n_observations=100, n_parameters=3 * J)
    return SimpleNamespace(fit=fit, n_items=J, estimation="ML", model=name, n_categories=2 if name in ("Rasch", "2PL", "3PL", "4PL") else 4)


def test_independent_programs_confirm_the_references():
    base = pd.read_csv(HERE / "BASE_R.csv").set_index(["case", "quantity"]).value
    assert len(base) == len(REFERENCE) and (base - REFERENCE).abs().max() < 1e-10
    info = REFERENCE[[q.startswith("info") for _, q in REFERENCE.index]]; assert (base[info.index] / info - 1).abs().max() < 1e-12
    # R mirt has a probability floor of its own: right for PCM, NRM and the two-dimensional cases, wrong for the binary, GRM and GPCM ones.
    for version in ("1.48", "1.49"):
        r = pd.read_csv(HERE / f"MIRT_{version}.csv").set_index(["case", "quantity"]).value; e = (r - REFERENCE[r.index]).abs().groupby("case").max()
        assert e[["PCM_10", "NRM_61", "Rasch_100", *cases.PLANE]].max() < 1e-10 and e[["2PL_9", "3PL_9", "4PL_9", "GRM_10", "GPCM_10"]].min() > .5


# 1. EAP under a probability floor ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", [c for c in cases.EAP if not c.startswith("Rasch")])
def test_page_eap_equals_the_exact_posterior(case):
    import mirt
    from core.irt_exact_eap import METHOD
    from ui.irt_python_library_view import _person_table
    name, items, x = cases.EAP[case]; out = outcome_of(name, items); y = np.array([x, [0] * len(x)])
    p = _person_table(dict(key=("audit", case), outcome=out), y, name, method="EAP"); u, s = REFERENCE[case, "theta"], REFERENCE[case, "SD"]
    got = p.loc[0, "Yetenek (θ)"], p.loc[0, "SH (θ)"]; error = max(abs(got[0] - u), abs(got[1] - s))
    assert p.loc[0, "Yöntem"] == METHOD and error < 1e-10 and error <= p.loc[0, "Quadrature max fark"] < 1e-6
    q = mirt.fscores(out.fit, y, method="EAP", n_quadpts=481); assert abs(q.theta[0] - u) > .05                 # the defect is in the library


def test_observed_rows_use_the_same_posterior():
    from core.irt_exact_eap import METHOD
    from core.irt_masked_univariate import observed_EAP
    name, items, x = cases.EAP["GRM_10"]; out = outcome_of(name, [*items, [1., -.5, 0., .5]])
    out.masked_profile = dict(partial=True)
    y = np.array([[*x, np.nan], [1, 2] * 4 + [1, 0, 1]], float); p = observed_EAP(out, y)
    assert abs(p.loc[0, "Yetenek (θ)"] - REFERENCE["GRM_10", "theta"]) < 1e-10 and p["Yöntem"].tolist() == [METHOD, "EAP"]


def test_long_rasch_forms_do_not_depend_on_61_nodes():
    import mirt
    from core.irt_rasch_wright import rasch_wright_tables
    name, items, x = cases.EAP["Rasch_100"]; out = outcome_of(name, items); x = np.array([x, [1] * 75 + [0] * 25])
    from core.irt_python_mirt_adapter import PythonMirtResult
    out = PythonMirtResult("Python mirt 1.2.0", "Rasch", 2, 100, 2, out.fit)
    p = rasch_wright_tables(out, pd.DataFrame(x), item_names=[f"I{j}" for j in range(100)])["persons"]
    old = mirt.fscores(out.fit, x, method="EAP", n_quadpts=61)
    assert abs(p.loc[0, "Posterior SD"] - REFERENCE["Rasch_100", "SD"]) < 1e-10 and abs(old.standard_error[0] - REFERENCE["Rasch_100", "SD"]) > 1e-3


def test_ordinary_scores_keep_the_library_values():
    import mirt
    from core.irt_exact_eap import corrected
    rng = np.random.default_rng(3); items = [[1 + .1 * j, .3 * j - 1.2, .1, .95] for j in range(8)]; out = outcome_of("4PL", items); x = rng.integers(0, 2, (40, 8))
    q = mirt.fscores(out.fit, x, method="EAP", n_quadpts=241); t, s = np.ravel(q.theta), np.ravel(q.standard_error)
    a, b, new, gap = corrected(out.fit.model, "4PL", x, t, s); assert not new.any() and np.array_equal(a, t) and np.array_equal(b, s) and gap.max() < 1e-6


# 2. two and three dimensions ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(cases.PLANE))
def test_plane_moments_match_and_the_bound_covers_the_error(case):
    from core import irt_multidim_modes as md
    a1, a2, d, r = cases.PLANE[case]; precision = np.linalg.inv([[1, r], [r, 1]]); y = np.array([1])
    A = np.array([[[0., 0.], [a1, a2]]]); B = np.array([[0., d]]); start = md.mode("nominal", A, B, y, precision)
    mean, C, logm, bound = md.moments("nominal", A, B, y, precision, start); ref = REFERENCE[case]
    e = np.r_[mean - ref[["F1", "F2"]], np.sqrt(np.diag(C)) - ref[["SD1", "SD2"]], C[0, 1] - ref["cov"], logm - ref["log_mass"]]
    assert abs(e).max() <= bound < 1e-4 and abs(e).max() < 2e-7


def test_two_lattices_can_share_their_error():
    """The audit's point: shifting a lattice by half a step on both axes leaves the error of the dual vector (1, 1) in place."""
    f = lambda t: np.exp(-(t ** 2).sum(-1) / 2) * expit(5 * (t[..., 0] + t[..., 1]) / np.sqrt(2) + 3); h = .9; k = np.arange(-20, 21) * h
    a = np.stack(np.meshgrid(k, k), -1); total = [f(a + s).sum() * h * h for s in (0, h / 2, [h / 2, 0])]
    assert abs(total[0] - total[1]) < abs(total[0] - total[2]) / 5


# 3. weak information ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("size", [1e-3, 1e-5, 1e-7, 1e-9])
def test_weak_nominal_items_are_located(size):
    from ui.irt_python_library_view import _person_table
    out = outcome_of("NRM", [[0., size, 2 * size, 3 * size, 0., 0., 0., 0.]] * 6); y = np.array([[1, 2, 1, 2, 1, 2], [0] * 6, [3] * 6])
    p = _person_table(dict(key=("weak", size), outcome=out, person_options=dict(modes=True)), y, "NRM", method="MLE")
    assert p["MLE sınıfı"].tolist() == ["Sonlu ve tek", "Sonlu MLE yok (−∞)", "Sonlu MLE yok (+∞)"] and p["Yetenek (θ)"].notna().tolist() == [True, False, False]
    assert abs(p.loc[0, "Yetenek (θ)"]) < 1e-3                                                 # the agreement limit of the page; the SE is above 300
    assert p.loc[0, "SH (θ)"] == pytest.approx(1 / (size * np.sqrt(6 * 1.25)), rel=1e-6)


def test_comparison_page_scores_do_not_depend_on_the_default_node_count():
    import mirt
    from core.irt_b14_persons_info import person_scores
    from core.irt_python_mirt_adapter import fit_python_mirt
    from validation.browser_e2e_polytomous_dif import ordinal_data
    x = ordinal_data(); fit = fit_python_mirt(x.to_numpy(int), model="PCM", n_categories=4).fit
    theta = person_scores(dict(result=fit, coded=x, model="PCM"))["θ"].to_numpy(); read = lambda n: np.ravel(mirt.fscores(fit, x.to_numpy(int), method="EAP", n_quadpts=n).theta)
    assert abs(theta - read(241)).max() < 1e-6 < 1e-4 < abs(read(None) - read(241)).max()


@pytest.mark.parametrize("model", ["GRM", "PCM", "GPCM", "NRM"])
def test_the_intended_change_of_the_golden_master_is_a_correction(model):
    """The only output of tools/golden_master.py this work changes: comparison-page EAP rows whose value on the library's 49 nodes was off by
    more than 1e-6. The reference is Simpson's rule on the category probabilities written out here."""
    import mirt
    from core.irt_b14 import fit_b14
    from core.irt_b14_persons_info import person_scores
    from tools.golden_master import _example
    bundle = _example(model); result = fit_b14(bundle["data"][bundle["items"]], model, categories=["A", "B", "C", "D"] if model == "NRM" else None)
    x = np.asarray(result["coded"], int); p = {k: np.asarray(v, float) for k, v in result["result"].model.parameters.items()}; t = np.linspace(-12, 12, 12001); f = -t * t / 2 + np.zeros((len(x), 1))
    for j in range(x.shape[1]):
        if model == "GRM":
            up = expit(p["discrimination"][j] * (t[:, None] - p["thresholds"][j])); q = np.log(np.c_[np.ones(len(t)), up] - np.c_[up, np.zeros(len(t))])
        else:
            z = np.outer(t, p["slopes"][j]) + p["intercepts"][j] if model == "NRM" else np.c_[np.zeros(len(t)), np.cumsum((p["discrimination"][j] if model == "GPCM" else 1.) * (t[:, None] - p["steps"][j]), 1)]
            q = z - np.log(np.exp(z).sum(1, keepdims=True))
        f = f + q[:, x[:, j]].T
    w = np.exp(f - f.max(1, keepdims=True)) * np.r_[1, np.tile([4, 2], 6000)[:-1], 1]; w /= w.sum(1, keepdims=True); mean = w @ t; sd = np.sqrt(w @ t ** 2 - mean ** 2)
    library = mirt.fscores(result["result"], x, method="EAP"); old = np.c_[np.ravel(library.theta), np.ravel(library.standard_error)]; page = person_scores(result); new = page[["θ", "SH(θ)"]].to_numpy()
    gap = abs(old - np.c_[mean, sd]).max(1); moved = (new != old).any(1)
    assert (np.flatnonzero(moved) + 1).tolist() == json.loads((HERE / "EAP_ROWS.json").read_text()).get(model, [])
    assert moved.any() == (model != "NRM") and np.array_equal(moved, gap > 1e-6) and np.array_equal(moved, page["Yöntem"].str.contains("yamuk")) and abs(new[moved] - np.c_[mean, sd][moved]).max(initial=0) < 1e-10


def test_independent_programs_on_weak_items():
    q = pd.read_csv(HERE / "WEAK.csv"); q["version"] = q.version.astype(str); truth = np.where(q.slopes == "0 51 102", 320 / 51, 0.); assert set(q.version) == {"1.48", "1.49"}
    assert abs(q.base_R - truth).max() < 1e-5 and (abs(q.mirt_ML - truth) > .01).groupby(q.version).sum().to_dict() == {"1.48": 3, "1.49": 2}


def test_solution_outside_the_page_bounds_is_not_called_finite_inside():
    from core.irt_nominal_modes import nominal_mle
    q = nominal_mle([[0, 51, 102]], [[0, 10, -640]], [1]); assert q["status"] == "outside_bounds" and q["theta"] == pytest.approx(320 / 51, abs=1e-12)
    q = nominal_mle([[0, 100, 200]], [[0, 10, -640]], [1]); assert q["status"] == "finite" and q["theta"] == pytest.approx(3.2, abs=1e-12)


# 4. 4PL refinement objective ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("J", [9, 17, 31])
def test_4pl_objective_and_score_are_those_of_the_stated_likelihood(J):
    from core.irt_4pl_ml_refine import _loglik
    a, b, c, d, x = cases.four(J); z, w = np.polynomial.hermite_e.hermegauss(61); v = np.r_[a, b, c, d]; logw = np.log(w / w.sum())
    value, score = _loglik(v, x, z, logw, J, True); ref = REFERENCE[f"objective_{J}"]
    assert value == pytest.approx(ref["GH61_logLik"], rel=1e-13) and score[2 * J - 1] == pytest.approx(ref["GH61_score_b_last"], rel=1e-10)
    inside = np.r_[a, b, np.full(J, .1), np.full(J, .8)]; g = _loglik(inside, x, z, logw, J, True)[1]; step = 1e-5 * np.eye(4 * J)
    fd = [(_loglik(inside + s, x, z, logw, J) - _loglik(inside - s, x, z, logw, J)) / 2e-5 for s in step]; np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-7)


# 5. information in the tails ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", list(cases.INFORMATION))
def test_information_is_exact_in_the_tails_and_the_librarys_own_elsewhere(case):
    from core.irt_b14_persons_info import information_table
    from core.irt_exact_information import TOLERANCE, of_model
    name, p = cases.INFORMATION[case]; out = outcome_of(name, [p]); ref = np.array([REFERENCE[case, f"info({t:g})"] for t in cases.THETA])
    q = information_table(dict(result=out.fit, items=["I1"], model=name), np.array(cases.THETA)); np.testing.assert_allclose(q["I_I1"], ref, rtol=2 * TOLERANCE)
    np.testing.assert_allclose(q["SEM(θ)"], ref ** -.5, rtol=2 * TOLERANCE); np.testing.assert_allclose(of_model(out.fit.model, name, cases.THETA)[:, 0], ref, rtol=1e-12)
    library = np.ravel(out.fit.model.information(np.array(cases.THETA)[:, None], item_idx=0)); good = abs(library / ref - 1) < TOLERANCE / 2
    assert np.array_equal(q["I_I1"][good], library[good]) and (q["I_I1"][~good] != library[~good]).all()          # correct library values stay bit for bit


def test_two_factor_information_equals_the_scalar_form_along_the_loading():
    import mirt.models as K
    from mirt.models.polytomous import NominalResponseModel
    from core.irt_exact_information import item_information, matrices
    a = np.array([[4., 3.], [1., .5]]); b = np.array([[-1., 0., 1.], [-.5, .2, 1.]]); t = np.array([[-3., -3.], [-3., 0.], [0., 0.], [1., 1.], [3., 3.]])
    g = K.GradedResponseModel(2, 4, n_factors=2); g.set_parameters(discrimination=a, thresholds=b); M = matrices(g, t, 2)
    for j in range(2):
        up = expit(np.c_[np.full(5, np.inf), (t @ a[j])[:, None] - a[j].sum() * b[j], np.full(5, -np.inf)]); w = up * (1 - up); P = -np.diff(up, axis=1); ok = P.min(1) > 1e-9
        np.testing.assert_allclose(M[ok, j, 0, 1], (np.diff(w, axis=1)[ok] ** 2 / P[ok]).sum(1) * a[j, 0] * a[j, 1], rtol=1e-6)
        np.testing.assert_allclose(M[ok, j], g.item_information_matrix(t, j)[ok], rtol=1e-6)
    s = np.array([[[0., 0.], [1., .5], [2., -1.]]]); c = np.array([[0., .3, -.2]]); n = NominalResponseModel(1, 3, n_factors=2); n.set_parameters(slopes=s, intercepts=c)
    np.testing.assert_allclose(matrices(n, t, 1)[:, 0], n.item_information_matrix(t, 0), rtol=1e-6)
    far = np.array([[9., 9.]]); assert g.item_information_matrix(far, 0).max() == 0 < matrices(g, far, 2)[0, 0].max()          # every other category is below 1e-10
    one = item_information("GRM", [1.], [7. * b[0]], [4], [63.])[0, 0]; assert matrices(g, far, 2)[0, 0, 0, 0] == pytest.approx(16 * one, rel=1e-12)

    from core.irt_exact_information import surfaces
    from core.irt_mirt_diagnostics import _directions
    from core.irt_multidim import surface_tables
    old = surface_tables(g, ["i1", "i2"], list(range(4)), 2); old["Directional_TIF"] = _directions(old["TIF"], 2, False)
    new = surfaces(dict(fit=SimpleNamespace(model=g), pattern=np.ones((2, 2)), coded=pd.DataFrame(np.zeros((1, 2)))), old)
    for k, v in new.items(): pd.testing.assert_frame_equal(v, old[k], check_exact=False, rtol=1e-5, atol=1e-8)
    exact = matrices(g, np.c_[old["SEM"][["Theta1", "Theta2"]]], 2); trace = np.trace(exact, axis1=2, axis2=3); was, now = (d["IIF"]["Information"].to_numpy().reshape(exact.shape) for d in (old, new))
    bad = abs(was - exact).max((2, 3)) > 1e-10 * trace; assert 0 < bad.sum() < bad.size and np.array_equal(now[~bad], was[~bad]) and (abs(now - exact).max((2, 3)) <= 1e-10 * trace).all()
    clean = ~bad.any(1); assert old["SEM"][clean].equals(new["SEM"][clean]) and np.array_equal(*(d["TIF"]["Information"].to_numpy().reshape(-1, 4)[clean] for d in (old, new)))


# 6. 3PL calibration -------------------------------------------------------------------------------------------------------------------------
def test_five_3pl_fits_are_confirmed_by_a_converged_independent_run():
    q = pd.read_csv(HERE / "CALIBRATION.csv").set_index("case"); old = pd.read_csv(ROOT / "validation/exact_integration/CALIBRATION_R.csv").set_index("case")
    points = pd.read_csv(ROOT / "validation/exact_integration/POINTS.csv")
    assert set(q.index) == set(points.case) and (old.nlminb_code == 1).all()                    # the earlier runs had not converged
    assert (q.code == 0).all() and (q.free_score_per_person.abs() < 1e-7).all() and (q.smallest_scaled_curvature > 1e-3).all()
    assert (q.largest_score_at_c0 < 0).all() and (q.c_at_0 == q.c_at_0_production).all() and (q.logLik_gap.abs() < 1e-8).all() and (q.largest_distance < 1e-5).all()


def test_cold_3pl_active_faces_and_full_scores():
    """Independent likelihood and physical score at the saved R coefficients, no refit."""
    from scipy.special import logsumexp
    from validation.irt_recovery.natural import CASES

    tab = pd.read_csv(HERE / "CALIBRATION_POLISHED.csv").set_index("case")
    assert tab.index.is_unique
    point = pd.read_csv(HERE / "COLD_POINTS.csv")
    original = pd.read_csv(ROOT / "validation/exact_integration/POINTS.csv")
    keys = ["case", "parameter", "item"]
    assert point[keys].equals(original[keys]) and set(tab.index) == set(original.case)
    assert (tab.code == 0).all() and (tab.smallest_scaled_curvature > 1e-3).all()
    assert (tab.logLik_gap.abs() < 1e-8).all() and (tab.largest_distance < 1e-5).all()
    assert (tab.free_score_per_person < 1e-7).all() and (tab.largest_score_at_c0 < 0).all()
    # GL32 on [-12,12] versus the independent R GL10 on [-9,9].
    z, w = np.polynomial.legendre.leggauss(32)
    t = (np.arange(-48, 48)[:, None]/4 + (1 + z)/8).ravel()
    lw = np.log(np.tile(w/8, 96)/np.sqrt(2*np.pi)) - t*t/2
    for name, row in tab.iterrows():
        q = point[point.case == name]
        target = original.loc[q.index, "value"].to_numpy()
        mask = q.active.to_numpy()
        for values in (q.before, q.after, target):
            np.testing.assert_array_equal(values == 0, mask)
        assert mask.sum() == row.c_at_0 == row.c_at_0_production
        assert np.max(abs(q.after - target)) < 1e-5
        x = CASES[name][2]()
        patterns, count = np.unique(np.nan_to_num(x, nan=-1.), axis=0, return_counts=True)
        a, b, c = q.after.to_numpy().reshape(3, -1)
        delta = t[:, None] - b
        s, r = expit(a*delta), expit(-a*delta)
        p, v = c + (1-c)*s, (1-c)*r
        logmass = (patterns == 1) @ np.log(p).T + (patterns == 0) @ np.log(v).T + lw
        ell = logsumexp(logmass, axis=1)
        post = count[:, None]*np.exp(logmass - ell[:, None])
        deriv = (post.T @ (patterns == 1))/p - (post.T @ (patterns == 0))/v
        grad = np.concatenate([(deriv*u).sum(0) for u in (v*s*delta, -a*v*s, r)])/len(x)
        assert abs(count @ ell - row.logLik) < 1e-8
        assert np.max(abs(grad - q.score)) < 1e-12
        assert max(grad[mask]) < 0 and max(abs(grad[~mask])) < 1e-7


def test_the_strip_factor_is_not_understated_and_the_finer_rule_is_audited(monkeypatch):
    from core import irt_observed_binary as ob
    rng = np.random.default_rng(8); t = rng.standard_normal(400); x = (rng.random((400, 6)) < expit(1.2 * (t[:, None] - np.linspace(-1, 1, 6)))).astype(float)
    start = np.r_[np.ones(6), np.linspace(-1, 1, 6)]; seen = []; audit = ob.audit
    monkeypatch.setattr(ob, "audit", lambda e, v: (seen.append(e.step), audit(e, v))[1])
    e, v, _, active, error = ob.solve_trapezoid(x, "2PL", start); assert not active.any() and seen == [e.step / 2] and error <= ob.TRAPEZOID_LIMIT
    coarse = ob.Engine(x, "2PL", "ML").trapezoid(2.); coarse.limits = ob.NATURAL; fine = ob.Engine(x, "2PL", "ML").trapezoid(1 / 64)
    assert abs(coarse(v)[0] - fine(v)[0]) <= coarse.quadrature_error(v)
    monkeypatch.setattr(ob, "audit", lambda e, v: (_ for _ in ()).throw(ValueError("eğrilik")))
    with pytest.raises(ValueError, match="eğrilik"): ob.solve_trapezoid(x, "2PL", start)


# 7. declaration and diagnostics -------------------------------------------------------------------------------------------------------------
def test_the_declaration_names_the_total_of_a_fixed_form():
    """Two equal items, the larger answer is reported. Given the reported total the choice is constant in theta, yet the score of that form
    is wrong; given the total on the same fixed form the choice depends on theta. Only the second reading is a valid condition."""
    t = np.linspace(-8, 8, 4001); p = expit(t); prior = np.exp(-t * t / 2)
    joint = (1 - p) ** 2                                                                       # item 1 reported with answer 0: both answers are 0
    reported_total_0 = joint / (1 - p) ** 2; same_form_total_0 = joint / (1 - p)
    assert np.ptp(reported_total_0) < 1e-12 and np.ptp(same_form_total_0) > .9
    mean = lambda w: (t * w).sum() / w.sum(); assert abs(mean(prior * joint) - mean(prior * (1 - p))) > .2
    import json
    from ui import irt_person_options as o
    text = json.loads((ROOT / "ui/locales/release.json").read_text(encoding="utf-8")); english = {v["tr"]: v["en"] for v in text.values()}
    source = (ROOT / "ui/irt_person_options.py").read_text(encoding="utf-8")
    assert "aynı formun toplam puanı" in o.MASK_DECLARED and "that same form" in english[o.MASK_DECLARED] and "Gözlenen toplam puan biliniyorken" not in source
    for page in ("irt_python_library_view", "irt_rsm_view"): assert "MASK_DECLARED" in (ROOT / f"ui/{page}.py").read_text(encoding="utf-8")


def test_diagnostics_report_the_score_and_claim_uniqueness_only_when_proved():
    from core import irt_person_modes as pm
    from ui.irt_python_library_view import _person_table
    b = np.array([-4.5] * 3 + [4.5] * 2)[:, None] + [-.5, .25, .75]; out = outcome_of("GRM", np.c_[np.ones(5), b]); y = np.array([[3, 0, 0, 3, 3], [1, 2, 0, 1, 2]])
    p = _person_table(dict(key=("kkt",), outcome=out, person_options=dict(modes=True)), y, "GRM", method="WLE")
    assert p["KKT artık"].abs().max() < 1e-6 and p["WLE mod denetimi"].notna().all()
    proved = p["WLE mod denetimi"] == "Tek en büyük değer doğrulandı"; assert (p.loc[proved, "WLE konum hatası sınırı"] <= 1e-6).all()
    assert "teklik kanıtlanmadı" in (ROOT / "core/irt_person_modes.py").read_text(encoding="utf-8") and pm.VERSION == "person-modes-2"


# 8. paths -----------------------------------------------------------------------------------------------------------------------------------
def test_no_test_compares_a_native_path_with_slashes():
    assert PureWindowsPath(r"C:\a\mirt_missing\EVIDENCE.json").as_posix().endswith("mirt_missing/EVIDENCE.json")
    pattern = re.compile(r"str\(\s*\w+\s*\)\s*(?:\.endswith|\.startswith|==)\s*\(?\s*f?[\"'][^\"']*/")
    assert not [(f.name, m) for f in (ROOT / "tests").glob("test_*.py") for m in pattern.findall(f.read_text(encoding="utf-8")) if f.name != Path(__file__).name]


# the running page ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("locale", ["tr", "en"])
def test_running_page_shows_and_exports_the_exact_score(locale, monkeypatch):
    import mirt
    from core.irt_exact_eap import METHOD
    from tests.test_person_options_ui import archive, intact, page
    from ui import irt_python_library_view as view
    data, out, *_ = archive("GRM", python=True); J = data.shape[1]; items, x = cases.easy_with_one_hard("GRM", J); p = np.array(items)
    out.fit.model.set_parameters(discrimination=p[:, 0], thresholds=p[:, 1:]); data.iloc[0] = x
    monkeypatch.setattr(mirt, "fit_mirt", lambda *a, **k: out.fit)
    for name in ("_charts", "_polytomous_inference"): monkeypatch.setattr(view, name, lambda *a, **k: None)
    app = page("GRM", data, locale); app.button(key="python_mirt_start_GRM").click().run(); assert not app.exception
    from core.irt_exact_eap import posterior
    from core import irt_exact_eap as ex
    u, s, *_ = posterior(ex.items(out.fit.model, "GRM"), np.array([x]))
    shown = next(d.value for d in app.dataframe if len(d.value) == len(data) and any("(θ)" in str(c) for c in d.value))
    # Rounding belongs to the display formatter. Require the actual score
    # and its uncertainty in their own columns, with no precision lost.
    cached = [v for k, v in app.session_state["python_mirt_person_scores"].items() if k[2:4] == ("GRM", "EAP")]
    assert len(cached) == 1 and intact(app)
    for field, reference in (("Yetenek (θ)", u), ("SH (θ)", s)):
        np.testing.assert_array_equal(shown[field].to_numpy(), cached[0][field].to_numpy())
        assert round(float(shown[field].iloc[0]), 4) == round(float(reference[0]), 4)
    note = "without a probability floor" if locale == "en" else "tabansız yamuk kuralıyla"; assert any(note in c.value for c in app.caption)
    from docx import Document
    doc = Document(io.BytesIO(app.session_state["_academic_history"]["MTK: Python mirt GRM"]["docx"]))
    cells = [c.text for t in doc.tables for row in t.rows for c in row.cells]; words = " ".join(q.text for q in doc.paragraphs)
    assert any(c.startswith(f"{float(u[0]):.3f}"[:5]) for c in cells) and any(n in words + " ".join(cells) for n in ("without a probability floor", "tabansız yamuk kuralıyla"))

# Independent re-audit of 877b9714 ---------------------------------------------

@pytest.mark.parametrize("direction", [-1., 1.])
@pytest.mark.parametrize("target,expected", [(6., "outside_bounds"), (6.+2**-25, "outside_bounds"),
                                             (5.99995, "boundary"), (5.99, "finite")])
def test_weak_nominal_root_requires_interior_bracket(direction, target, expected):
    from core.irt_nominal_modes import nominal_mle
    from ui.irt_python_library_view import _person_table
    # For the middle category the score has the sign of t - theta.
    t = direction * target
    slope = 2.**-30
    a = np.tile([0., slope, 2*slope], (6, 1))
    b = np.tile([0., -6., -2*slope*t], (6, 1))
    x = np.ones((1, 6))
    result = nominal_mle(a, b, x[0])
    assert result["status"] == expected
    from mirt.models.polytomous import NominalResponseModel
    out = outcome_of("NRM", [[0, 1, 2, 3, 0, 0, 0, 0]] * 6)
    model = NominalResponseModel(6, 3)
    model.set_parameters(slopes=a, intercepts=b)
    model._is_fitted = True
    import dataclasses
    out.fit = dataclasses.replace(out.fit, model=model)
    out.n_categories = 3
    page = _person_table(dict(key=("wall", t), outcome=out, person_options={"modes": True}), x, "NRM", method="MLE")
    if expected != "finite":
        assert page[["Yetenek (θ)", "SH (θ)"]].isna().all().all()
        assert page["MLE sınıfı"].iloc[0] != "Sonlu ve tek"
    else:
        assert page["Yetenek (θ)"].iloc[0] == pytest.approx(t, abs=1e-5)


def test_refusal_band_on_both_replaced_and_native_scores():
    from core.irt_nominal_modes import nominal_mle
    from core.irt_person_modes import graded_mle
    from ui.irt_python_library_view import _person_table
    for slope in (1e-7, 1e-4):
        t = 5.99995
        row = [0., slope, 2*slope, slope, 0., 0., -2*slope*t, 0.]
        out = outcome_of("NRM", [row]*6)
        page = _person_table(dict(key=("band", slope), outcome=out), np.ones((1, 6)), "NRM", method="MLE")
        assert page[["Yetenek (θ)", "SH (θ)"]].isna().all().all()
    assert nominal_mle([[0, 1, 2]], [[0, 0, -12]], [1])["status"] == "outside_bounds"
    assert graded_mle([1, 1], [[t], [t]], [2, 2], [1, 0])["status"] == "boundary"


def test_exact_eap_does_not_recode_negative_category_as_missing():
    from core.irt_exact_eap import posterior_scores
    out = outcome_of("GRM", [[1., -1., 0., 1.]]*3)
    with pytest.raises(ValueError):
        posterior_scores(out, np.array([[0., 1., -2.]]))


def test_4pl_full_triangle_and_physical_stationarity():
    from core.irt_4pl_ml_refine import _physical, _projected, _loss, _loglik
    q, w = np.polynomial.hermite_e.hermegauss(61)
    lw = np.log(w/w.sum())
    N = 4_000_000
    for d in (2/N, 1e-6, 1.):
        v = np.array([1., 0., 0., d])
        np.testing.assert_allclose(_physical(np.r_[v[:3], -np.log(d)], 1), v, rtol=2e-15, atol=0)
        terms = [_loglik(v, np.array([[x]]), q, lw, 1, True) for x in (1., 0.)]
        ll = terms[0][0] + (N-1)*terms[1][0]
        g = (terms[0][1] + (N-1)*terms[1][1])/N
        assert ll == pytest.approx(np.log(d/2)+(N-1)*np.log1p(-d/2), abs=2e-8)
        assert g[3] == pytest.approx((1-N*d/2)/(N*d*(1-d/2)), abs=1e-12)
        assert _projected(v, g, [(.1,5.),(-6.,6.),(0.,.5),(0.,1.)])[3] == g[3]
    v[3] = 0.
    assert _loglik(v, np.array([[1.]]), q, lw, 1) == -np.inf
    ll, g = _loglik(v, np.array([[0.]]), q, lw, 1, True)
    np.testing.assert_allclose([ll, *g], [0,0,0,-.5,-.5], atol=1e-14)
    v = np.array([1.25, .4, .15, .3])
    loss = lambda z: _loss(z, np.array([[1.],[0.],[0.]]), q, lw, 1)
    fd = [(loss(v+h)[0]-loss(v-h)[0])/2e-5 for h in np.eye(4)*1e-5]
    np.testing.assert_allclose(loss(v)[1], fd, atol=1e-8, rtol=1e-6)


def test_golden_score_changes_never_cover_other_fields(tmp_path, monkeypatch):
    import copy
    from tools import golden_master as gm
    before, after = [1., .5, "old"], [1.25, .4, "new"]
    def frame():
        return {"__frame__": ["Sıra", "Ham puan", "θ", "SH(θ)", "Yöntem"],
                "rows": [[1, 7, *before], [2, 10, *before]]}
    old = {"b14": {m: {"persons": frame(), "tables": {"Kişi Yetenekleri": frame()}}
                   for m in ("GRM", "PCM", "GPCM")}}
    monkeypatch.setattr(gm, "_reviewed_scores", lambda *_: {1: (before, after)})
    new = copy.deepcopy(old)
    gm.apply_reviewed_eap(new)
    left, right = tmp_path/"left.gz", tmp_path/"right.gz"
    gm.save(old, left)
    gm.save(new, right)
    args = ["compare", str(left), str(right), "--review-b14-eap"]
    assert gm.main(args) == 0
    for m in new["b14"]:
        for i, j in [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 2)]:
            for table in ("persons", "tables"):
                corrupt = copy.deepcopy(new)
                t = corrupt["b14"][m][table]
                if table == "tables":
                    t = t["Kişi Yetenekleri"]
                t["rows"][i][j] = -999
                gm.save(corrupt, right)
                assert gm.main(args) == 1
    with pytest.raises(ValueError):
        gm.main(args + ["--intended", "/b14/GRM/persons/rows["])
