"""4PL ML: d may fall below .5 (library EM box [.5,1] removed by post-EM refinement); MAP and other models unchanged."""
import numpy as np, pytest
pytest.importorskip("mirt")
from core.irt_python_mirt_adapter import fit_python_mirt
from core.irt_4pl_ml_refine import refine_outcome


def _data(seed=7, n=1500):
    r = np.random.default_rng(seed); th = r.standard_normal(n)
    a = np.r_[1.2, 1.5, 1.0, 1.8, 1.3, 1.1, 1.6, 1.4]; b = np.r_[-1, -.5, 0, .3, .6, 1, -.2, .2]
    c = np.r_[.1, .05, .15, .1, .05, .1, .1, .05]; d = np.r_[.35, .95, .9, .97, .92, .9, .95, .93]
    p = c + (d - c) / (1 + np.exp(-a * (th[:, None] - b)))
    return (r.random(p.shape) < p).astype(int)


def test_4pl_ml_refinement_frees_upper_asymptote_and_keeps_valid_4pl():
    x = _data(); em = fit_python_mirt(x, model="4PL", estimation="ML", n_quadpts=41)
    assert np.ravel(em.fit.model.parameters["upper"]).min() == pytest.approx(.5, abs=1e-6)   # library EM box
    o, info = refine_outcome(em, x); m = o.fit.model
    a, c, d = (np.ravel(m.parameters[k]) for k in ("discrimination", "guessing", "upper"))
    assert info["accepted"] and info["logLik"] >= info["logLik_em"] and info["projected_gradient"] < 1e-2
    assert d[0] < .5 and (a > 0).all() and (c >= 0).all() and (c < d).all() and (d <= 1).all()
    assert o.fit.log_likelihood == pytest.approx(info["logLik"])
    assert all(np.isnan(np.asarray(v, float)).all() for v in o.fit.standard_errors.values())  # EM SEs not reused
    from core.irt_binary_inference import parameter_inference
    assert parameter_inference(o.fit, "4PL", [f"i{j}" for j in range(x.shape[1])], "ML")[0] is None   # no SE/CI


@pytest.mark.parametrize("model,est", [("4PL", "MAP"), ("3PL", "ML"), ("2PL", "ML")])
def test_refinement_is_scoped_to_4pl_ml(model, est):
    x = _data(n=600); o = fit_python_mirt(x, model=model, estimation=est, n_quadpts=21)
    assert refine_outcome(o, x) == (o, None)
