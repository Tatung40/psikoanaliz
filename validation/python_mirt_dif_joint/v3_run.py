"""Run the protocol v3 evaluation for one part and print a compact verdict."""
import json
import sys
from pathlib import Path
from validation.python_mirt_dif_joint.v3_evaluate import evaluate

src, out, part = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
rfile = out / f"r_v3_{part}.json"
rv3 = json.loads(rfile.read_text()) if rfile.exists() else []
kw = {}
if part == "4PL":
    p201 = out / "python_v3_4pl_201.json"
    kw = dict(py_coefs={str(r["row"]): r["coefficients"] for r in json.loads(p201.read_text())} if p201.exists() else {},
              py_scheme="python201", r_scheme="r201")
F, Q, s = evaluate(src, rv3, part, **kw)
if part == "4PL" and (out / "python_v3_4pl_cpu.json").exists(): s["python_cpu"] = json.loads((out / "python_v3_4pl_cpu.json").read_text())
F.to_csv(out / f"v3_{part}_rows.csv", index=False); Q.to_csv(out / f"v3_{part}_lr.csv", index=False)
(out / f"v3_{part}_summary.json").write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1))
print(F.to_csv(index=False))
