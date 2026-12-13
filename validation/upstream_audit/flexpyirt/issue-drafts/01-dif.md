# DIF scheme="add" can break existing equality constraints and construct a nonnested null

Verified on flexpyirt 0.3.0, Python 3.12.14, JAX 0.8.1 with float64. Current main remains `ede8d8df756cc527ae3d6aab14f8021b34acd1db` as checked on 2026-12-13. Set `JAX_ENABLE_X64=True` before running.

Adding cross-group equality can silently remove an existing cross-item equality. This changes both the tested hypothesis and the reported degrees of freedom.

In this example, the baseline has three free intercepts with `j_C = i_C`. Testing equality of i across groups must imply `i_A = i_B = i_C = j_C`, leaving one free intercept. `set_shared()` in `_dif.py` relabels only tested rows, leaving `j_C` free of that equality. The resulting two-parameter model is not nested in the baseline.

Observed LR is 10.43617 on 1 df, p=.001236. The explicit nested fit gives LR 14.42928522 on 2 df, p=.00073573349. All fits converge. This changes the nominal decision at .001. The example checks nesting, without claiming small-sample chi-square calibration.

```python
from flexpyirt import BAEM, Model, Rasch, Normal, Quadrature, fit
import pandas as pd, numpy as np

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
null = t.copy()
null.loc[i | (j & c), "free_id"] = 0
h = run(null)
row = b.dif(y, group=g, items=["i"], params=["d"]).iloc[0]
assert b.converged and h.converged and row.converged
print(row[["x2", "df", "p"]])
print("Explicit nested LR", 2 * (b.loglik - h.loglik))
# Regression expectations, currently fail
assert row.df == 2
np.testing.assert_allclose(row.x2, 2 * (b.loglik - h.loglik), atol=1e-7)
```

A minimal correction is to merge complete original `free_id` classes when adding equality. [Proposed scoped patch](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/patches/01-dif.diff) passes the regression for compatible bounds and no priors. Broader constraint combinations need their own validation.

[Executed original and patched evidence](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/results/cases.txt), [full reproducer](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/group.py), [independent R calculations](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/results/reference.txt). The R calculations use pinned mirt/TAM probability kernels with direct marginal integration, rather than full package fits. Related #25/#26 introduce sharing and DIF, without reporting this failure.
