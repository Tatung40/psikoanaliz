"""Production reliability values behind MASTER_CTT_R_REFERENCE.json. Usage: python python_values.py OUT_DIR (PYTHONPATH=.)."""
import json, sys
import numpy as np
from core import reliability_extended as RX
from core.reliability import compute_reliability_indices
from validation.ctt_reference.python_values import fixtures

out = {}
for name, x in fixtures().items():
    x.to_csv(f"{sys.argv[1]}/{name}.csv", index=False)
    r = compute_reliability_indices(x, list(x), is_dichotomous=name == "binary"); v = x.to_numpy(float)
    out[name] = dict(alpha=r["cronbach_alpha"], omega_std_ml=r["mcdonald_omega"], omega_raw_ml=r["mcdonald_omega_raw"], kr21=r.get("kr21"),
                     sb_odd_even=r.get("spearman_brown_odd_even"), guttman_l4_odd_even=r.get("guttman_lambda4"),
                     cov=RX.reliability_family(np.cov(v, rowvar=False)), cor=RX.reliability_family(np.corrcoef(v, rowvar=False)))
json.dump(out, open(f"{sys.argv[1]}/python.json", "w"), indent=1, default=float)
