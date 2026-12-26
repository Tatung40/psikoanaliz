"""Optional ML search outside the library's limits: same maximum inside, finite maxima outside, refusal when none exists."""
import json
from pathlib import Path

import numpy as np
import pytest

from core import irt_masked_univariate as masked
from core import irt_observed_binary as binary
from core import irt_modal_completion as scores
from core import irt_observed_polytomous as poly
from core import irt_polytomous_methods as native_scores
from core import irt_polytomous_modal_completion as poly_scores
from validation.irt_recovery import cases, natural

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / "validation/irt_recovery/R_NATURAL.json").read_text())


@pytest.mark.parametrize("name", ["grm_wall_2136", "3pl_1000x10_8", "gpcm_weak_masked", "2pl_weak_masked"])
def test_box_refusal_becomes_the_model_maximum(name):
    with pytest.raises(ValueError):
        natural.solve(name, False)
    _, x, items, out = natural.solve(name)
    from core.equating_link_uncertainty import sampling_packet
    with pytest.raises(ValueError):
        sampling_packet(out, x, items)
    r = masked.curvature(out, x, items)
    first, ref = next(iter(r["tables"].values())), REFERENCE[name]
    assert np.max(abs(first["Kestirim"] - np.array(ref["parameters"]))) <= 1e-6
    assert r["metadata"]["Amaç"] == pytest.approx(ref["objective"], abs=1e-7) and r["metadata"]["KKT_N"] <= 1e-9
    assert r["metadata"]["Kütüphane_sınırı_dışı"] == "I0"
    assert r["metadata"]["Kestirim_yolu"] == out.solver_settings["solver"] and out.solver_settings["solver"].endswith("+natural-space-1")
    relabelled = dict(out.solver_settings, solver=out.solver_settings["solver"].split("+")[0])
    out.solver_settings, kept = relabelled, out.solver_settings
    with pytest.raises(ValueError):                         # the default route's label cannot be borrowed
        masked.curvature(out, x, items)
    out.solver_settings = kept
    if ref["boundary"]:
        assert set(r["tables"]) == {"Madde_Kestirimleri"} and np.flatnonzero(first["Kestirim"] == 0).tolist() == ref["boundary"]
    else:
        assert np.allclose(first.iloc[:, 2], ref["SE"], rtol=1e-6)
    assert masked.observed_EAP(out, x)["Yetenek (θ)"].notna().all()


@pytest.mark.parametrize("name", ["3pl_1000x10_3", "3pl_500x15_4"])
def test_unbounded_slope_and_node_dependence_stay_refused(name):
    with pytest.raises(ValueError, match="doğrulanabilir bir ML|integral düğümleriyle"):
        natural.solve(name)


@pytest.mark.parametrize("name", ["grm_masked_refused_seed9", "3pl_ml_boundary_1000x10"])
def test_inside_the_limits_nothing_changes(name):
    model, _, _, C, data = cases.CASES[name]
    x = data()
    items = [f"I{j}" for j in range(x.shape[1])]
    a, b = (masked.fit_partial(x, model=model, n_categories=C if C > 2 else None, items=items, natural=n, **poly.SETTINGS) for n in (False, True))
    for key, value in a.fit.model.parameters.items():
        assert np.allclose(value, b.fit.model.parameters[key], atol=1e-7, rtol=0)
    assert a.solver_settings["solver"] in (poly.VERSION, binary.VERSION)
    assert b.masked_profile["outside"] == () and "natural" not in a.masked_profile


def test_only_on_request_and_only_for_supported_ml():
    x = natural.weak("GPCM", 1)
    items = [f"I{j}" for j in range(7)]
    for model in ("PCM", "NRM"):
        with pytest.raises(ValueError, match="Sınır dışı arama"):
            poly.fit_numeric(x, model, 4, items, natural=True)
    for case, estimation in (("3PL", "MAP"), ("2PL", "MAP"), ("1PL_fixed", "ML")):
        with pytest.raises(ValueError, match="Sınır dışı arama"):
            binary.fit_numeric((x > 1).astype(float), case, estimation, items, natural=True)
    with pytest.raises(ValueError, match="Sınır dışı arama"):
        masked.fit_partial(cases.CASES["grm_masked_refused_seed9"][4](), model="GRM", n_categories=4, items=list("ABCDEFGH"),
                           natural=True, **masked.SETTINGS)


def test_wle_guard_also_covers_polytomous_results():
    _, x, _, out = natural.solve("grm_wall_2136")
    assert out.masked_profile["outside"] == ("I0",)
    a, b = (m.person_scores(out, x, method="WLE") for m in (native_scores, poly_scores))
    assert a.equals(b) and b["Yetenek (θ)"].notna().all()     # one maximum for everyone here, so nothing is hidden


def test_only_the_global_wle_is_shown_outside_the_limits():
    _, x, _, out = natural.solve("3pl_1000x10_8")
    frame = scores.person_scores(out, x, method="WLE")
    hidden = frame["Durum"].str.startswith("Birden çok yerel")
    assert hidden.sum() == 3 and frame.loc[hidden, "Yetenek (θ)"].isna().all() and frame.loc[~hidden, "Yetenek (θ)"].notna().all()
