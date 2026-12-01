"""Dependency probe: rerun an equating compare script with every iterative scipy solver output perturbed by a relative
1e-9 (PERTURB=1). Leaves that move are solver-dependent; leaves that stay bit-identical are closed-form."""
import os, sys, runpy, numpy as np
if os.environ.get("PERTURB") == "1":
    import scipy.optimize as so
    def bump(v):
        a = np.asarray(v, float); return a * (1 + 1e-9) + 1e-12
    def wrap_res(f):
        def g(*a, **k):
            r = f(*a, **k); r.x = bump(r.x) if np.ndim(r.x) else float(bump(r.x)); return r
        return g
    def wrap_scalar(f):
        def g(*a, **k):
            r = f(*a, **k)
            return (float(bump(r[0])),) + tuple(r[1:]) if isinstance(r, tuple) else float(bump(r))
        return g
    for n in ("minimize", "minimize_scalar", "least_squares"): setattr(so, n, wrap_res(getattr(so, n)))
    for n in ("brentq", "fminbound"): setattr(so, n, wrap_scalar(getattr(so, n)))
from pathlib import Path
_EQ = Path(__file__).resolve().parent; sys.path.insert(0, str(_EQ.parents[1])); sys.path.insert(0, str(_EQ))
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
