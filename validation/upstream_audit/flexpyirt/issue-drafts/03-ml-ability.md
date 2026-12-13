# 3PL ML scoring can return minus infinity despite a finite global maximum

Verified on flexpyirt 0.3.0, Python 3.12.14, JAX 0.8.1 with float64. Current main remains `ede8d8df756cc527ae3d6aab14f8021b34acd1db` as checked on 2026-12-13. Set `JAX_ENABLE_X64=True` before running.

With fixed items, ML scoring returns `theta=-inf, se=NaN` for the mixed response below. The finite global maximum is θ=2.346364765 with likelihood .262126578 and observed-curvature SE .837843233. The fixed-item helper is copied from `tests/test_m4_scoring.py`.

Let x=exp(θ−2). The likelihood is `.8*(.2+x³)/((1+x³)*(1+x))`. At x=1 it is .24, exceeding both limiting values .16 and 0. Its derivative has the sign of `−.2+2.4x²+1.2x³−x⁶`. The signs at 0,1,∞ and two coefficient sign changes establish exactly two positive stationary points. The larger is the unique global maximum.

A single EAP-start Newton search and endpoint comparisons in `_scoring.py` miss this maximum.

```python
from flexpyirt import Model, ThreePL, fit, FitResult
import numpy as np
import pandas as pd

def _fixed_3pl(a: list[float], d: list[float], g: list[float]) -> FitResult:
    """Build a 3PL FitResult with exact fixed item and standard-normal latent parameters."""
    items = [f"c{j}" for j in range(1, len(a) + 1)]
    dummy = pd.DataFrame(np.vstack([np.zeros(len(a)), np.ones(len(a))]), columns=items)
    spec = Model.uniform(ThreePL(), items=items)
    table = spec.parameter_table(dummy)
    vals = []
    for item, param in zip(table["item"], table["param"], strict=True):
        if item == "__latent__":
            vals.append(0.0 if param == "mean" else 1.0)
        else:
            idx = items.index(item)
            if param == "a":
                vals.append(float(a[idx]))
            elif param == "d":
                vals.append(float(d[idx]))
            elif param == "g":
                vals.append(float(g[idx]))
            else:
                vals.append(1.0)
    table["value"] = vals
    table["free"] = False
    return fit(spec, dummy, table=table, se=None)


r = _fixed_3pl([3., 1.], [-6., -2.], [.2, .2])
y = pd.DataFrame([[1, 0]], columns=["c1", "c2"])
ml = r.score(y, method="ML")
print(ml)
# Regression expectation, currently fails
np.testing.assert_allclose(ml.iloc[0].to_numpy(), [2.346364765199, .837843232775], atol=1e-6)
```

[Proposed extra-start patch](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/patches/03-ml.diff) recovers this example and preserves the archived plateau, extreme-response and missing-response controls. It adds a Newton start from an 81-point grid. This remains a heuristic with extra cost and supplies no general global-optimization guarantee.

[Executed evidence](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/results/cases.txt), [regression and controls](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/score.py), [independent mirt-kernel R maximization](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/results/reference.txt). The existing `test_ml_3pl_bimodal_global_supremum_returns_neg_inf` covers the opposite likelihood ordering where the plateau wins. This example has a finite maximum and a moderate SE, so the high-SE convention does not explain it. #20 concerns separate mirt defects.
