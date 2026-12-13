# profile_ci() drops the profiled parameter prior from the restricted objective

Verified on flexpyirt 0.3.0, Python 3.12.14, JAX 0.8.1 with float64. Current main remains `ede8d8df756cc527ae3d6aab14f8021b34acd1db` as checked on 2026-12-13. Set `JAX_ENABLE_X64=True` before running.

The documented posterior profile uses different objectives for the unrestricted and restricted fits. Temporarily fixing the selected coordinate removes it from the free vector and drops its prior. `inference.py` then compares the restricted `run.log_posterior` against an unrestricted value that includes that prior.

For the symmetric two-item example, the optimum is zero and the selected prior contributes exactly −πv², including its constant. The computed deviance is therefore short by 2πv².

Observed 95% endpoints are ±1.384803729, identical to the no-prior control. Expected posterior-profile endpoints are ±0.679052722. The actual posterior deviance at the reported endpoint is 15.890606, against the cutoff 3.841459. This concerns the documented posterior objective, without asserting frequentist coverage or Bayesian credible-interval interpretation.

```python
from flexpyirt import Model, TwoPL, BAEM, fit, Normal, NormalPrior, Quadrature
import numpy as np
import pandas as pd

y = pd.DataFrame([[0, 0], [1, 1], [0, 1], [1, 0]] * 3, columns=["i", "j"])
m = Model.uniform(TwoPL(), items=y.columns).with_latent(Normal.standard())
m = m.prior(param="d", dist=NormalPrior(0, 1 / np.sqrt(2 * np.pi)), items=["i"])
t = m.parameter_table(y)
t.loc[t.param == "a", ["free", "value"]] = [False, 1.0]
t.loc[t.param == "d", "value"] = 0.0
r = fit(m, y, table=t, method=BAEM(max_iter=2000, tol=1e-10),
        quadrature=Quadrature.equispaced(41, bounds=(-6, 6)))
assert r.converged
ci = r.profile_ci(y, params=["i.d"]).iloc[0]
print(ci)
# Regression expectation, currently fails
np.testing.assert_allclose([ci.lower, ci.upper], [-0.679052721504, 0.679052721504], atol=1e-6)
```

Restore the temporarily fixed coordinate's original log prior exactly once in each restricted objective, including the higher-maximum comparison. [Proposed patch](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/patches/02-prior.diff) produces ±0.679052740 and preserves the no-prior control.

[Executed evidence](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/results/cases.txt), [regression and no-prior control](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/profile.py), [independent R objectives and Hessians](https://github.com/Tatung40/psikoanaliz/blob/ed433b5886a241e853262354eeb4d861fa68127c/validation/upstream_audit/flexpyirt/results/reference.txt). R uses pinned mirt/TAM kernels and independent integration/optimization, rather than full package fits. Related #182/#195 introduce profiling. This failure is separate from unconverged nuisance refits.
