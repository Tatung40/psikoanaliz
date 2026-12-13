from base import np, pd, FactorAnalyzer, x, y, C, P, fit
from factor_analyzer.rotator import Rotator
from scipy.optimize import linear_sum_assignment
import warnings, sys

from pathlib import Path
import factor_analyzer
assert Path(factor_analyzer.__file__).resolve().parents[1] == Path(sys.argv[1]).resolve()
patched = sys.argv[1] in ("patched", "units")
mx = lambda v: np.abs(v).max()


def compare(a, name):
    r = np.loadtxt(name)
    b = a.get_model_implied_cov()
    l, e = a.get_standard_errors()
    diff = np.array([a.log_likelihood_, a.aic_, a.bic_]) - r[:3]
    cov = mx(b.flatten() - r[3 : 3 + b.size])
    se = mx(np.r_[l.flatten(order="F"), e] - r[3 + b.size :])
    print(name, getattr(a, "n_obs_", a.n_obs), diff, cov, se, l[0, 0], r[3 + b.size])
    if patched:
        assert mx(diff) < 0.001 and cov < 0.001 and se < 0.0001
    elif name == "small":
        assert a.log_likelihood_ == 0 and r[0] > 3000
    elif name == "fixed":
        assert l[0, 0] > 0.06 and r[3 + b.size] == 0
    elif name == "full":
        assert abs(diff[1] - 20) < 0.001 and abs(diff[2] - 10 * np.log(1000)) < 0.001


compare(fit(x, np.repeat(np.eye(2, dtype=int), 4, axis=0)), "full")
z = x[:, :4].copy()
compare(fit(z, bounds=[(0.8, 0.8)] + [(None, None)] * 8), "fixed")
compare(
    fit(z / 10, bounds=[(None, None)] * 4 + [(0.005, None)] * 4 + [(1, 1)]), "small"
)
a = fit(z, impute="drop")
z[500:, 0] = np.nan
compare(a.fit(z), "half")
assert getattr(a, "n_obs_", a.n_obs) == (500 if patched else 1000)
compare(fit(z, impute="drop"), "half")
for t in [0.1, 0]:
    z = x[:, :4].copy()
    z[:, 3] = z[:, 2] + t * z[:, 3]
    with warnings.catch_warnings(record=True) as w:
        try:
            a = fit(z)
            print(
                "near",
                t,
                np.linalg.eigvalsh(a.cov_)[0],
                np.linalg.eigvalsh(a.get_model_implied_cov()),
                a.log_likelihood_,
                [str(i.message) for i in w if i.category == UserWarning],
            )
            assert not patched
        except np.linalg.LinAlgError as exc:
            assert patched and "positive definite" in str(exc)
            print("indefinite rejected")
try:
    print("under", fit(x[:, :2]).get_standard_errors())
    assert not patched
except ValueError as exc:
    assert patched and "Rank-deficient" in str(exc)
    print("under rejected")
L = np.loadtxt("L")


def align(b, c):
    i, j = linear_sum_assignment(-abs(b.T @ c))
    return np.eye(len(i))[:, j] * np.sign((b * c[:, j]).sum(0))


for g in [0, 0.5, -1, "varimax"]:
    a = Rotator(method="varimax" if g == "varimax" else "oblimin", gamma=g).fit(L)
    c = np.loadtxt("varimax" if g == "varimax" else "pat" + str(g))
    q = align(a.loadings_, c)
    d = mx(a.loadings_ - c @ q)
    print(g, d, a.phi_ if g != "varimax" else "")
    if g in [0, "varimax"]:
        assert d < 1e-6
a = FactorAnalyzer(3, rotation="oblimin").fit(y)
q = align(a.loadings_, np.loadtxt("pat0"))
r = q.T @ np.loadtxt("phi0") @ q
print(a.phi_, r)
d = [
    mx(a.phi_ - r),
    mx(a.structure_ - a.loadings_ @ r),
    mx(a.transform(y) - np.loadtxt("scores") @ q),
]
print("phi structure scores", d)
if patched:
    assert max(d) < 1e-6
# Compare sufficiency without changing fitted parameters or the score path.
for rot in [None, "varimax", "oblimin", "promax"]:
    a = FactorAnalyzer(3, method="ml", rotation=rot).fit(y)
    stat = np.array(a.sufficiency(len(y)))
    print("ML", rot, stat)
    if patched or rot in (None, "varimax"):
        np.testing.assert_allclose(stat, np.loadtxt("suff"), atol=2e-5)
    else:
        assert abs(stat[0] - np.loadtxt("suff")[0]) > 1
        a.get_communalities = lambda: (a.structure_ * a.loadings_).sum(1)
        np.testing.assert_allclose(a.sufficiency(len(y)), np.loadtxt("suff"), atol=2e-5)
from sklearn.base import clone

z = x[:, :4].copy()
z[:, 3] = z[:, 2] + 0.1 * z[:, 3]
bounds = [(None, None)] * 4 + [(0.005, None)] * 4 + [(1, 1)]
with warnings.catch_warnings():
    warnings.simplefilter("error", UserWarning)
    a = fit(z, bounds=bounds, tol=1e-12)
r = np.loadtxt("bounded")
l = a.loadings_.ravel()
est = np.r_[a.log_likelihood_, l * np.sign(l[0]), a.error_vars_.ravel()]
print("bounded", est, "max error", mx(est - r))
if patched:
    np.testing.assert_allclose(est, r, rtol=0, atol=0.0002)
else:
    print("historical bounded tolerance", "FAIL" if mx(est - r) > 0.0002 else "PASS")
assert min(est[5:]) >= 0.005
np.linalg.cholesky(a.get_model_implied_cov())
assert a.transform(z).shape == (len(z), 1)
assert clone(a).bounds == bounds
if patched:
    assert clone(a).n_obs is None
    c = fit(a.cov_, is_cov_matrix=True, n_obs=1000, bounds=bounds, tol=1e-12)
    assert abs(a.log_likelihood_ - c.log_likelihood_) < 0.0001
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fit(x[:, :4], max_iter=1)
        assert any("failed to converge" in str(i.message) for i in w)
    print("clone, transform, covariance input, iteration limit warning verified")
for k in [0, 0.125]:
    a = Rotator(method="equamax", kappa=k).fit(L)
    r = np.loadtxt("cf" + str(k))
    err = mx(a.loadings_ - r @ align(a.loadings_, r))
    print("#90 kappa", k, "max error", err)
    assert err < 1e-5
frame = pd.DataFrame(x, columns=["V" + str(i) for i in range(1, 9)])
spec = P.parse_model_specification_from_dict(
    frame, {"F1": list(frame)[:4], "F2": list(frame)[4:]}
)
a = C(spec, disp=False).fit(frame)
shuffled = frame.iloc[:, [4, 1, 2, 3, 0, 5, 6, 7]]
b = C(spec, disp=False).fit(shuffled)
print(
    "#146 positional covariance and transform drift",
    mx(a.cov_ - b.cov_),
    mx(a.transform(frame) - a.transform(shuffled)),
)
np.testing.assert_allclose(b.cov_, np.cov(shuffled, rowvar=False, ddof=0))
assert mx(a.transform(frame) - a.transform(shuffled)) > 0.1

# Compare live R CFA output with archived references, including undefined SEs.

for key in ["full", "small", "fixed", "half", "bounded", "suff", "under"]:
    frozen = Path(__file__).parent / "results" / "reference" / key
    np.testing.assert_allclose(
        np.genfromtxt(key, missing_values="NA"),
        np.genfromtxt(frozen, missing_values="NA"),
        atol=1e-5,
        rtol=1e-7,
        equal_nan=True,
    )
