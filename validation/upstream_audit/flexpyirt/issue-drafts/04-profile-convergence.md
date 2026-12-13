# profile_ci() silently uses unconverged nuisance refits to calculate endpoints

Verified on flexpyirt 0.3.0, Python 3.12.14, JAX 0.8.1 with float64. Current main remains `ede8d8df756cc527ae3d6aab14f8021b34acd1db` as checked on 2026-12-13. Set `JAX_ENABLE_X64=True` before running.

A converged original fit does not ensure that the restricted refits converge. `profile_ci()` retains the original iteration budget, tightens tolerance and uses `_run_em()` outputs without checking convergence.

The example has no priors. Its symmetric original fit converges in one iteration, while restricted nuisance fits exhaust that budget. Observed endpoints are ±2.275756507 without a warning. With a sufficient budget they are ±2.350977960, matching independent R calculations. The actual profile deviance at the early endpoint is 3.601219, below the intended 3.841459.

With an exact unrestricted top, a suboptimal nuisance objective underestimates the restricted supremum and inflates the computed deviance. This failure is independent of the missing-prior problem.

```python
from flexpyirt import Model, TwoPL, BAEM, fit, Normal, NormalPrior, Quadrature
import numpy as np
import pandas as pd

y = pd.DataFrame([[0, 0], [1, 1], [0, 1], [1, 0]] * 3, columns=["i", "j"])
m = Model.uniform(TwoPL(), items=y.columns).with_latent(Normal.standard())
t = m.parameter_table(y)
t.loc[t.param == "a", ["free", "value"]] = [False, 3.0]
t.loc[t.param == "d", "value"] = 0.0
for steps in [1, 2000]:
    r = fit(m, y, table=t, method=BAEM(max_iter=steps, tol=1e-10),
            quadrature=Quadrature.equispaced(41, bounds=(-6, 6)))
    assert r.converged  # exact symmetric optimum, even with one iteration
    print(steps, r.profile_ci(y, params=["i.d"])[["lower", "upper"]])
```

A minimal guard checks convergence and finite objectives in unrestricted and restricted refits. [Proposed guard](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/patches/04-refit.diff), applied after the separate prior patch, raises `RuntimeError` for this restricted failure and preserves the high-budget result. This changes failure handling and provides no optimizer recovery.

Regression expectation is an explicit failure for this restricted nonconvergence, or successful recovery to ±2.350977960. A silent finite interval is unacceptable. [Executed regression](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/profile.py) exercises the restricted guard and high-budget control. The unrestricted guard is precautionary, not separately exercised in that evidence.

[Original and patched outputs](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/results/cases.txt), [independent R results](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/results/reference.txt). R uses pinned mirt/TAM kernels with direct optimization. Related #217/#230/#231 extend refit support without reporting this failure.
