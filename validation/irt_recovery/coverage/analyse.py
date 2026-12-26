"""python analyse.py OUTDIR   Frozen decision rule. Refuses to report before all 5,000 sets are terminal."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from run import TRUTH
rows = sorted((json.loads(l) for f in Path(sys.argv[1]).glob("2-*.jsonl") for l in f.open()), key=lambda r: r["rep"])
if [r["rep"] for r in rows] != list(range(5000)):
    raise SystemExit(f"INCOMPLETE: {len(rows)} terminal sets, no claim")
H = np.array([r["hit"] for r in rows], float); bad = np.array([r["reason"] is not None for r in rows])
assert not H[bad].any()
print("refusals", int(bad.sum()), dict(Counter(r["reason"] for r in rows if r["reason"])))
V, E = (np.array([r[k] for r in rows if not r["reason"]]) for k in ("v", "se")); slope = np.arange(32) % 4 == 0
for name, s in (("slopes", slope), ("thresholds", ~slope)):
    m = H[:, s].mean(1); p = m.mean(); se = m.std(ddof=1) / 5000 ** .5; lo, hi = p - 2.69 * se, p + 2.69 * se
    gates = dict(refusals=bool(bad.sum() <= 50), MCSE=bool(se <= .004), point=bool(abs(p - .95) <= .02), band=bool(lo >= .925 and hi <= .975))
    z = (V[:, s] - TRUTH[s]) / E[:, s]
    print(name, "covered", int(H[:, s].sum()), "of", H[:, s].size, f"coverage {p:.6f} MCSE {se:.6f} band [{lo:.6f}, {hi:.6f}]", gates, "PASSED" if all(gates.values()) else "FAILED")
    print("  among solved %.6f" % H[~bad][:, s].mean(), "missed: estimate low %.4f high %.4f" % ((z < -1.96).mean(), (z > 1.96).mean()))
    print("  itemwise", H[:, s].mean(0).round(4).tolist())
    print("  bias", (V[:, s].mean(0) - TRUTH[s]).round(4).tolist()); print("  mean SE / empirical SD", (E[:, s].mean(0) / V[:, s].std(0, ddof=1)).round(3).tolist())
print("CPU s", round(sum(r["cpu"] for r in rows), 1))
