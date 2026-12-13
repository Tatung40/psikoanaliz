"""TAM fixed-grid latent mass M(eta) = sum_q 0.2*dnorm(theta_q; mu, sigma), theta_q = -6..6 step .2 (61 nodes, no
renormalization). Summing response probabilities over all patterns gives M(eta), so the TAM objective equals the
normalized likelihood minus N*log M(eta). LR distortion = 2N|log M(eta_full) - log M(eta_base)| <= 4N max|log M|.
EXACT up to double precision (finite sums); the bound is over an eta box containing the archived base center."""
import json, numpy as np
from scipy.stats import norm
th = np.linspace(-6, 6, 61); logM = lambda m, v: float(np.log((0.2 * norm.pdf(th, m, np.sqrt(v))).sum()))
base = dict(mean=-0.0669548340844624, variance=0.911984421022189, N=300)      # archived summary.csv
box = [(m, v) for m in np.linspace(-.5, .5, 41) for v in np.linspace(.5, 1.5, 41)]
worst = max(abs(logM(m, v)) for m, v in box)
res = dict(logM_base=logM(base["mean"], base["variance"]), box="mean [-.5,.5] x variance [.5,1.5] (archived base center -.067, .912)", max_abs_logM_box=worst,
           LR_distortion_bound=4 * base["N"] * worst, registered_LR_gap_gate=1e-5,
           verdict="Unnormalized mass is numerically 1 on the box: LR distortion bound below 1e-5 gate" if 4 * base["N"] * worst < 1e-5 else "Distortion bound exceeds gate")
json.dump(res, open("validation/inferential_mfrm_mass/TAM_MASS.json", "w"), indent=1); print(res)
