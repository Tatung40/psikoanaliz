from flexpyirt import Model, TwoPL, BAEM, fit, Normal, NormalPrior, Quadrature
import numpy as np, pandas as pd, warnings, sys
from flexpyirt.errors import ConvergenceWarning

y = pd.DataFrame([[0, 0], [1, 1], [0, 1], [1, 0]] * 3, columns=["i", "j"])
for kind, a, steps in [
    ("prior", 1.0, 2000),
    ("control", 1.0, 2000),
    ("limit", 3.0, 1),
    ("full", 3.0, 2000),
]:
    m = Model.uniform(TwoPL(), items=y.columns).with_latent(Normal.standard())
    if kind == "prior":
        m = m.prior(
            param="d", dist=NormalPrior(0.0, 1 / np.sqrt(2 * np.pi)), items=["i"]
        )
    t = m.parameter_table(y)
    t.loc[t.param == "a", ["free", "value"]] = [False, a]
    t.loc[t.param == "d", "value"] = 0.0
    r = fit(
        m,
        y,
        table=t,
        method=BAEM(max_iter=steps, tol=1e-10),
        quadrature=Quadrature.equispaced(41, bounds=(-6, 6)),
    )
    assert r.converged
    with warnings.catch_warnings(record=True) as ws:
        try:
            ci = r.profile_ci(y, params=["i.d"]).iloc[0]
        except RuntimeError as e:
            assert (
                kind == "limit"
                and "restricted EM refit failed" in str(e)
                and "patched" in sys.argv
            )
            print("limit", str(e))
            continue
    print(
        kind,
        r.loglik,
        r.vcov.diagonal() ** 0.5,
        ci.lower,
        ci.upper,
        [str(w.message) for w in ws],
        flush=True,
    )
    assert not ws
    if kind == "full":
        np.testing.assert_allclose(
            [ci.lower, ci.upper], [-2.350977960225, 2.350977960225], atol=1e-6
        )
        continue
    expected = (
        {"prior": 0.679052721504, "control": 1.384803732445}
        if "patched" in sys.argv
        else {
            "prior": 1.384803732445,
            "control": 1.384803732445,
            "limit": 2.275756507274122,
        }
    )
    np.testing.assert_allclose(
        [ci.lower, ci.upper], [-expected[kind], expected[kind]], atol=1e-6
    )
