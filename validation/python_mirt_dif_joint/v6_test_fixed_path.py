"""Regression test: corrected evaluate-only path reproduces the verified r201 evaluator within 1e-5 on archived row-80 coefficients."""
import json
import re
import tempfile
from pathlib import Path
from validation.python_mirt_dif_joint.v6 import rfit6

EV = Path("validation/evidence/recovery_v5/recovery")
rows = json.loads(re.sub(r"\bNaN\b", "null", (EV / "rows.json").read_text()))[0]
st = {s["start"]: s for s in rows["starts"]}
sets = {"EM_S3": (json.loads((EV / "80_S3.json").read_text())["coefficients"], -12701.3053604531),
        "POL_S3": (st["S3"]["coefficients"], st["S3"]["native_loglik"]), "POL_S5": (st["S5"]["coefficients"], st["S5"]["native_loglik"])}
bad = []
with tempfile.TemporaryDirectory() as d:
    for name, (coef, target) in sets.items():
        r = rfit6(dict(row=80, mode="eval", quadpts=201, values=coef), Path(d) / f"{name}.json")
        gap = abs(r["loglik"] - target) if "loglik" in r else float("inf")
        print(name, r.get("loglik"), target, gap, r.get("max_value_diff"), r.get("error", ""))
        if gap > 1e-5: bad.append(name)
assert not bad, f"corrected evaluate-only path fails: {bad}"
print("PASS")
