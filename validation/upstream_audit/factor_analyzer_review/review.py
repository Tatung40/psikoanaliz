from base import *
import sys, warnings, inspect
from sklearn.base import clone
from factor_analyzer.rotator import Rotator
import factor_analyzer.confirmatory_factor_analyzer as mod
from unittest.mock import patch
from fixefa import X

np.set_printoptions(precision=9)
name = sys.argv[1]
cl = name == "cl"
from pathlib import Path

assert Path(mod.__file__).resolve().parents[1] == Path(name).resolve()
print(name, inspect.signature(C))
z = x[:, :4].copy()
free = (None, None)


def size(a):
    return (a.aic_ + 2 * a.log_likelihood_) / 2


def score(a):
    r = np.loadtxt("bart")
    old = pd.read_csv(
        "main/tests/expected/test11/transform_cfa_none_2_test11.csv", header=None
    ).values
    out = a.transform(x)
    bad = abs(out - old) > 0.1 * np.maximum(abs(out), abs(old))
    print(
        "Bartlett max err",
        abs(out - r).max(),
        "old",
        abs(old - r).max(),
        "failed",
        bad.sum(),
        out[bad],
        r[bad],
        old[bad],
    )


m = np.repeat(np.eye(2, dtype=int), 4, axis=0)
a = fit(x, m)
score(a)
for bound in [[(4, 4), (4, 4), (0.8, 0.8)], [(1, 1), (1, 1), (0.2, 0.2)]]:
    a = fit(x, m, bounds=[free] * 24 + bound)
    print("phi", a.factor_varcovs_[0, 1], a.log_likelihood_, size(a))
    assert (
        abs(a.factor_varcovs_[0, 1] - (0.8 if cl and bound[0][0] == 4 else 0.2)) < 1e-8
    )
a = fit(z, bounds=[(0.8, 0.8)] + [free] * 8)
print("fixed", size(a), a.log_likelihood_, a.get_standard_errors()[0][0])
assert size(a) == dict(main=13, cl=12, codex=11)[name]
a = fit(z)
print("clone", clone(a).n_obs, "set_params", a.set_params(n_obs=711).fit(z[:500]).n_obs)
if not cl:
    old = mod.minimize

    def spy(*args, **kw):
        print("tol passed?", kw.get("tol", "OMITTED"))
        return old(*args, **kw)

    with patch.object(mod, "minimize", spy):
        fit(z, tol=1e-12)
for rot in [None, "oblimin", "promax"]:
    a = FactorAnalyzer(3, method="ml", rotation=rot).fit(X)
    print(rot, a.sufficiency(500)[0])
    if rot:
        a.get_communalities = lambda: (a.loadings_ * a.structure_).sum(1)
        print("intervene", a.sufficiency(500)[0])
if not cl:
    sys.exit(0)
Y = pd.DataFrame(x, columns=["V" + str(i) for i in range(1, 9)])
s = P.parse_model_specification_from_dict(Y, {"a": list(Y)[:4], "b": list(Y)[4:]})
a = C(s).fit(Y)
print("frame", abs(a.transform(Y) - a.transform(Y[Y.columns[::-1]])).max().max())


def test(S, bounds=None, **kw):
    return fit(S, is_cov_matrix=True, n_obs=300, bounds=bounds, **kw)


S = np.full((3, 3), 0.4)
np.fill_diagonal(S, 1)
for B in [
    [(None, 0)] * 3 + [free] * 4,
    [(0.6, 0.6)] * 3 + [(0.6, 0.6)] * 3 + [(1, 1)],
    [(0.5, 0.5)] + [free] * 6,
]:
    try:
        a = test(S, B)
        print(
            "KKT",
            a.converged_,
            a.kkt_residual_,
            a.log_likelihood_,
            a.loadings_.T,
            a.get_standard_errors()[0].T,
        )
    except Exception as e:
        print(type(e).__name__, str(e))
print("feasible negative", test(S, [(None, -0.01)] * 3 + [free] * 4).log_likelihood_)
H = np.array([[1, 0.3, 0.3], [0.3, 1, 0.001], [0.3, 0.001, 1]])
a = test(H, [free] * 3 + [(0.005, None)] * 3 + [free])
print("bound", a.error_vars_.T, a.get_standard_errors()[1])
ridge = np.array([[1.0, 0, 0], [0, 1, 0.3], [0, 0.3, 1]])
a = test(ridge)
print("ridge", a.loadings_.T, a.get_standard_errors()[0].T)
for r in [0.35, 0.4, 0.8]:
    V = np.outer([0, r, 0.3 / r], [0, r, 0.3 / r])
    np.fill_diagonal(V, 1)
    print("ridge equivalent", r, abs(V - ridge).max())
