from flexpyirt import BAEM, Model, Rasch, Normal, Quadrature, fit
import sys, pandas as pd, numpy as np

pat = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
freq = np.array([[4, 4, 1, 1], [4, 4, 1, 1], [1, 1, 1, 7]])
y = pd.DataFrame(
    np.repeat(np.tile(pat, (3, 1)), freq.ravel(), axis=0), columns=["i", "j"]
)
g = np.repeat(["A", "B", "C"], 10)
spec = Model.uniform(Rasch(), items=y.columns).with_groups(
    **{n: Normal.standard() for n in "ABC"}
)
t = spec.parameter_table(y, group=g)
i = (t.item == "i") & (t.param == "d")
j = (t.item == "j") & (t.param == "d")
c = t.group == "C"
t.loc[j & ~c, ["free", "free_id", "value"]] = [False, -1, 0.0]
t.loc[j & c, "free_id"] = int(t.loc[i & c, "free_id"].iloc[0])
t.loc[i | (j & c), "value"] = 0.0


def run(t):
    return fit(
        spec,
        y,
        group=g,
        table=t,
        method=BAEM(tol=1e-9),
        quadrature=Quadrature.equispaced(41, bounds=(-6, 6)),
        se=None,
    )


b = run(t)
print(
    b, b.parameters.query("free")[["group", "item", "free_id", "estimate"]], flush=True
)
null = t.copy()
null.loc[i | (j & c), "free_id"] = 0
h = run(null)
print(h, 2 * (b.loglik - h.loglik), flush=True)
row = b.dif(y, group=g, items=["i"], params=["d"]).iloc[0]
print(row)
assert b.converged and h.converged and row.converged
np.testing.assert_allclose(
    [b.loglik, h.loglik], [-33.71966635974, -40.93430896821], rtol=0, atol=1e-7
)
if "patched" in sys.argv:
    assert row.df == 2 and row.p < 0.001
    np.testing.assert_allclose(row.x2, 2 * (b.loglik - h.loglik), atol=1e-7)
else:
    assert row.df == 1 and row.p > 0.001
    np.testing.assert_allclose(row.x2, 10.43617, atol=1e-5)
