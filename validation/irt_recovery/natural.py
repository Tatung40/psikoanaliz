"""ML outside the library's limits. Usage: python natural.py OUTDIR [case ...]; then NATURAL=1 Rscript verify.R OUTDIR."""
import sys
import numpy as np
from scipy.special import expit
from core import irt_observed_binary as binary, irt_observed_polytomous as poly
from core.irt_masked_univariate import fit_partial
from validation.integrated_irt.check import sim
from validation.irt_recovery import cases
from validation.poly_recovery import native

WALL = (82, 141, 243, 322, 1145, 1183, 2136, 2191, 2227, 2282, 2760, 2950, 3035, 3797, 4132, 4848)      # archived refusals
GUESS = [(1000, 10, s) for s in (3, 4, 5, 8, 9)] + [(500, 15, s) for s in (0, 1, 4, 5, 7, 8)]             # refused 3PL ML sets


def weak(model, seed, miss=.1, N=600, J=7):
    """One weak item whose first threshold or step is -7.5 (GPCM) or whose difficulty is -11 (2PL)."""
    r = np.random.default_rng(seed); t = r.normal(size=N)[:, None]; a = np.r_[.35, r.uniform(.9, 1.8, J - 1)]
    b = np.linspace(-1.2, 1.2, J)[:, None] + ([0.] if model == "2PL" else [-1., 0., 1.]); b[0] = [-11.] if model == "2PL" else [-7.5, -3., 0.]
    z = a[:, None] * (t[:, :, None] - b)
    if model == "2PL":
        x = (r.random((N, J)) < expit(z[..., 0])).astype(float)
    else:
        w = np.exp(np.concatenate([np.zeros((N, J, 1)), z.cumsum(2)], 2)); x = (r.random((N, J))[..., None] > (w / w.sum(2, keepdims=True)).cumsum(2)[..., :-1]).sum(2).astype(float)
    x[r.random(x.shape) < miss] = np.nan
    return x


CASES = {**{f"grm_wall_{r}": ("GRM", 4, lambda r=r: native.data(2, 2, r)[1]) for r in WALL},
         **{f"3pl_{N}x{J}_{s}": ("3PL", 2, lambda N=N, J=J, s=s: sim(N, J, 3, "r", 9000 + s)) for N, J, s in GUESS},
         "gpcm_weak_masked": ("GPCM", 4, lambda: weak("GPCM", 1)), "gpcm_weak_complete": ("GPCM", 4, lambda: weak("GPCM", 2, 0.)),
         "2pl_weak_masked": ("2PL", 2, lambda: weak("2PL", 1))}


def solve(name, natural=True):
    model, C, data = CASES[name]; x = data(); items = [f"I{j}" for j in range(x.shape[1])]
    if np.isnan(x).any():
        out = fit_partial(x, model=model, items=items, n_categories=C if C > 2 else None, natural=natural, **poly.SETTINGS)
    elif C > 2:
        out = poly.fit_numeric(x, model, C, items, natural)
    else:
        out = binary.fit_numeric(x, model, "ML", items, natural)
    return model, x, items, out


if __name__ == "__main__":
    cases.solve = solve
    cases.main(sys.argv[1], sys.argv[2:] or list(CASES))
