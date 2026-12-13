import factor_analyzer, pathlib

units = pathlib.Path(factor_analyzer.__file__).resolve().parents[1].name == "units"
from base import C, fit, pd, np
from fisher import scoring, z, near
from unittest.mock import patch
from factor_analyzer.rotator import Rotator
import warnings
from scipy.optimize import minimize
import factor_analyzer.confirmatory_factor_analyzer as module


def fixture(name):
    path = "main/tests/expected/test07/loading_uls_" + name + "_2_test07.csv"
    return pd.read_csv(path, index_col=0).values


L = fixture("none")
for method, kappa in [("quartimax", 0), ("equamax", 0), ("equamax", 1 / 23)]:
    diff = abs(
        Rotator(method=method, kappa=kappa).fit_transform(L) - fixture("equamax")
    )
    print(
        method,
        kappa,
        "fixture error",
        diff.max(),
        "fraction within .1",
        np.mean(diff < 0.1),
    )
    if kappa == 0:
        assert diff.max() < 1e-10
    else:
        assert np.mean(diff < 0.1) < 0.95

# Single-factor objective. Positive residuals are not required here.
original = C._objective


def barrier(self, v, S, L):
    try:
        np.linalg.cholesky(np.outer(v[:4], v[:4]) + np.diag(v[4:8]))
    except np.linalg.LinAlgError:
        return np.inf
    return original(self, v, S, L)


def capture(*args, **kwargs):
    res = minimize(*args, **kwargs)
    print("optimizer", res.success, res.message)
    return res


for data in (z / 10, near, z):
    with patch.object(C, "_objective", barrier), patch.object(
        module, "minimize", capture
    ), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        a = fit(data)
        ll = a.log_likelihood_
        print(
            "infinity LL",
            ll,
            set(str(i.message) for i in w if issubclass(i.category, RuntimeWarning)),
        )
        if not units and data is not z and data is not near:
            assert ll < np.loadtxt("scale-1")[0] - 100
            assert any("subtract" in str(i.message) for i in w)
for k in range(-2, 3):
    s = 10.0**k
    r = np.loadtxt("scale" + str(k))
    ll, u, it, pg = scoring(z * s, floor=0.005 * s * s)
    cov = (np.outer(u[:4], u[:4]) + np.diag(u[4:])) / s**2
    err = abs(ll - r[0])
    ce = abs(cov.ravel() - r[1:]).max()
    print("Fisher", k, it, pg, err, ce)
    assert min(u[4:]) >= 0.005 * s * s and err < 1e-5 and ce < 0.0002
    bounds = [(None, None)] * 4 + [(0.005 * s * s, None)] * 4 + [(1, 1)]
    a = fit(z * s, bounds=bounds, tol=1e-12)
    print(
        "direct L-BFGS-B",
        k,
        abs(a.log_likelihood_ - r[0]),
        abs(a.get_model_implied_cov().ravel() / s**2 - r[1:]).max(),
    )
    if units:
        assert abs(a.log_likelihood_ - r[0]) < 1e-5
        assert abs(a.get_model_implied_cov().ravel() / s**2 - r[1:]).max() < 0.0002
