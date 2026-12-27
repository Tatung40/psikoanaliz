"""Accurate integration: 3PL calibration with a proved error, multidimensional person scores, GRM WLE with unequal category counts.
References: validation/exact_integration (base R and R mirt; no shared code)."""
import sys
import zipfile
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import irt_masked_univariate as masked
from core import irt_multidim_modes as M
from core import irt_observed_binary as binary
from core import irt_person_modes as persons
from validation.irt_recovery import natural

HERE = Path(__file__).resolve().parents[1] / "validation/exact_integration"
sys.path.insert(0, str(HERE))
import multidim_fixture as fixture  # noqa: E402

POINTS = pd.read_csv(HERE / "POINTS.csv")
CHECK = pd.read_csv(HERE / "CALIBRATION_R.csv").set_index("case")


def calibrate(name, **options):
    x = natural.CASES[name][2](); items = [f"I{j}" for j in range(x.shape[1])]
    return x, items, masked.fit_partial(x, model="3PL", items=items, natural=True, **binary.SETTINGS, **options)


@pytest.mark.parametrize("name", ["3pl_1000x10_5", "3pl_500x15_4", "3pl_500x15_5", "3pl_500x15_7", "3pl_500x15_8"])
def test_trapezoid_recovers_the_quadrature_refusals(name):
    x, items, out = calibrate(name, trapezoid=True)
    binary.verified(out, x, items); report = masked.curvature(out, x, items); review = dict(out.numeric_review[1])
    reference = POINTS[POINTS.case == name].value.to_numpy()
    assert np.max(abs(binary.vector(out.fit.model, "3PL") - reference)) <= 1e-6
    assert abs(review["logLik"] - CHECK.logL[name]) <= 1e-6 and review["quadrature_error"] <= binary.TRAPEZOID_LIMIT
    assert CHECK.interior_score_per_person[name] <= 1e-8 and CHECK.score_at_c0_per_person[name] < 0      # maximum of base R's likelihood
    assert out.solver_settings["solver"] == binary.TRAPEZOID_VERSION and report["metadata"]["LogL integral hata sınırı"] <= 1e-8


def test_the_gh61_route_and_the_steep_cases_are_still_refused():
    with pytest.raises(ValueError, match="integral düğümleriyle"):
        calibrate("3pl_500x15_5")
    for name in ("3pl_1000x10_3", "3pl_500x15_1"):                     # the likelihood still rises beyond the largest slope searched
        with pytest.raises(ValueError):
            calibrate(name, trapezoid=True)
    x = natural.CASES["3pl_500x15_5"][2]()
    for kind, options in (("3PL", dict(natural=False)), ("GRM", dict(natural=True, n_categories=4))):
        with pytest.raises(ValueError):
            masked.fit_partial(x, model=kind, trapezoid=True, **options, **binary.SETTINGS)


def test_proved_bound_covers_the_actual_error():
    x = natural.CASES["3pl_500x15_5"][2](); v = POINTS[POINTS.case == "3pl_500x15_5"].value.to_numpy()
    fine = binary.Engine(x, "3PL", "ML").trapezoid(1 / 128)(v)[0]; seen = []
    for step in (1 / 8, 1 / 12, 1 / 16):
        e = binary.Engine(x, "3PL", "ML").trapezoid(step); bound = e.quadrature_error(v); error = abs(e(v)[0] - fine); seen.append(bound)
        assert error <= bound + 1e-9
    assert np.isfinite(seen[-1]) and seen[-1] < 1e-2 and abs(binary.Engine(x, "3PL", "ML")(v)[0] - fine) > 1e-4                 # GH61


def test_multidimensional_scores_match_base_r_and_r_mirt():
    reference = pd.read_csv(HERE / "MULTIDIM_R.csv")
    for s, z in enumerate(fixture.sets(), 1):
        (mode, _, mean, cov, logm, gap), seen = M.persons(fixture.outcome(*z)); q = reference[reference.set == s]
        sd = np.sqrt(np.einsum("nqq->nq", cov)); near = lambda names, v, tol: np.max(abs(q[names].to_numpy() - v)) <= tol
        assert seen.all() and gap.max() <= M.TOLERANCE
        assert near(["e1", "e2"], mean, 1e-6) and near(["s1", "s2"], sd, 1e-6) and near(["m1", "m2"], mode, 1e-6)
        assert near(["logm"], logm[:, None], 1e-6)
        if z[0] in ("2PL", "GRM"):
            assert near(["mirt1", "mirt2"], mean, 1e-6) and near(["mirts1", "mirts2"], sd, 1e-6)


def steep(n=60):
    from core.irt_multidim import fit, report
    from scipy.special import expit
    g = np.random.default_rng(5); J = 24; pattern = np.zeros((J, 2), bool); pattern[:12, 0] = True; pattern[12:, 1] = True
    a = pattern * g.uniform(1.6, 2.4, (J, 1)); t = g.multivariate_normal([0, 0], [[1, .5], [.5, 1]], n)
    x = pd.DataFrame((g.random((n, J)) < expit(t @ a.T - g.normal(0, 1, J))) * 1, columns=[f"I{j}" for j in range(J)])
    return x, pattern, fit, report


def test_page_report_keeps_the_grid_table_and_replays(monkeypatch, tmp_path):
    from core import reproducible as base
    from ui.reproducible_capture import begin, bundle, python_code, replay_manifest
    from ui import irt_python_library_view as view
    x, pattern, *_ = steep(); monkeypatch.setattr(view.st, "session_state", {}); recorder = begin("multidim-modes-replay")
    try:
        out = base.public_call("core.irt_multidim", "fit", x, "2PL", pattern.tolist(), correlated=True, n_quadpts=9, tol=1e-4)
        old = base.public_call("core.irt_multidim", "report", out, list(x.index)); new = base.public_call("core.irt_multidim_modes", "refine", out, old)
    finally:
        base.finish()
    pd.testing.assert_frame_equal(new["tables"][M.GRID], old["tables"]["EAP"]); F = ["F1", "F2"]
    (mode, _, mean, *_), _ = M.persons(out)
    assert np.array_equal(new["tables"]["EAP"][F], mean) and np.array_equal(new["tables"]["MAP"][F], mode)
    meta = new["metadata"]; assert meta["Fixed_grid_largest_error"] > .01 and meta["LogLik"] == old["metadata"]["LogLik"]
    assert meta["Persons_without_accurate_score"] == 0 and "Person_integration" not in old["metadata"]
    again = M.refine(out, new); pd.testing.assert_frame_equal(again["tables"][M.GRID], old["tables"]["EAP"])                     # idempotent
    manifest = replay_manifest(recorder); assert not manifest["unsupported"], manifest["unsupported"]
    code = python_code(manifest); assert "irt_multidim_modes" in code
    with zipfile.ZipFile(io.BytesIO(bundle(manifest, code))) as z:
        z.extractall(tmp_path)
    script = tmp_path / "analysis.py"; script.write_text(code); monkeypatch.setattr(sys, "argv", [str(script)])
    exec(compile(code, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


def test_unanswered_rows_and_large_problems_are_labelled(monkeypatch):
    *_, a, places, r, x = list(fixture.sets())[0]; x = np.vstack([x, np.full(x.shape[1], np.nan)]); out = fixture.outcome("2PL", a, places, r, x)
    table = pd.DataFrame(dict(ID=range(len(x)), F1=0., F2=0., Posterior_SD_F1=1., Posterior_SD_F2=1.)); result = dict(metadata={}, tables=dict(EAP=table))
    new = M.refine(out, result); assert new["tables"]["EAP"].iloc[-1, 1:].isna().all() and new["tables"]["EAP"].iloc[:-1].notna().all().all()
    monkeypatch.setattr(M, "LIMITS", {2: 3}); kept = M.refine(out, result)
    assert kept["metadata"]["Person_integration"] == M.REFUSED and kept["tables"]["EAP"] is table


def test_graded_wle_with_unequal_category_counts_matches_base_r():
    rows = pd.read_csv(HERE / "GRM_UNEQUAL.csv"); reference = pd.read_csv(HERE / "GRM_UNEQUAL_R.csv")
    for (_, d), r in zip(rows.groupby("set"), reference.itertuples()):
        b = [np.array(list(map(float, str(v).split()))) for v in d.b]; C = np.array([len(v) + 1 for v in b])
        places = np.full((len(b), max(C) - 1), np.nan)
        for j, v in enumerate(b):
            places[j, :len(v)] = v
        q = persons.solver("GRM", d.a.to_numpy(), places, C, persons.BOUNDS, "WLE")(d.x.to_numpy(float))
        assert q["status"] in ("highest", "certified") and abs(q["theta"] - r.theta) <= 1e-6 and abs(q["SE"] - r.se) <= 1e-6


def test_english_word_figures_keep_the_plotted_numbers():
    import plotly.graph_objects as go
    from ui.academic_word import _plotly_png
    from ui.i18n import figure
    x = np.linspace(-3, 3, 7); z = np.arange(6.).reshape(2, 3)
    both = [go.Figure(go.Scatter(x=x, y=x ** 2, name="Madde")), go.Figure(go.Heatmap(z=z, x=["a1", "a2", "a3"], y=["i", "j"]))]
    line, heat = (figure(f, "en") for f in both)
    assert np.array_equal(line.data[0].x, x) and np.array_equal(line.data[0].y, x ** 2) and np.array_equal(heat.data[0].z, z)
    assert all(_plotly_png("c", figure(f, "en"))[1] == _plotly_png("c", figure(f, "tr"))[1] for f in both[1:])


def test_steep_profiles_follow_a_supremum_at_infinite_slope():
    table = pd.read_csv(HERE / "STEEP_PROFILE.csv")
    for _, d in table.groupby("case"):
        assert (np.diff(d.logL) > 0).all() and (d.derivative > 0).all() and d.slope.max() >= 35
        limit = (d.derivative * d.slope ** 3 / 2)[d.slope >= 20]; assert limit.max() / limit.min() < 1.1
