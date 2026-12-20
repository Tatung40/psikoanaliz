"""RECOVERY_PROTOCOL_V6: unchanged V5 recovery with the corrected R evaluate-only path (v6_fit.R)."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from validation.python_mirt_dif_joint import v5
from validation.python_mirt_dif_joint.v4 import SRC

HERE = Path(__file__).parent; PF = HERE / "RECOVERY_PROTOCOL_V6.json"; V6 = json.loads(PF.read_text())


def strip_eval(text):
    i = text.index('if (a$mode == "eval") {'); j = text.index('quit(save = "no")\n}', i) + len('quit(save = "no")\n}')
    return text[:i] + text[j:]


def gate():
    bad = []
    ok, c = v5.frozen(PF)
    if not ok: bad.append(f"V6 protocol not frozen {c}")
    bad += [f"frozen input {p}" for p, h in V6["frozen_inputs"].items() if v5.sha(p) != h]
    if strip_eval((HERE / "v6_fit.R").read_text()) != strip_eval((HERE / "v4_fit.R").read_text()): bad.append("v6_fit.R differs outside the eval block")
    print(json.dumps(dict(v6_failures=bad)))
    if bad: sys.exit("V6 GATE FAILED: " + "; ".join(bad))
    v5.gate("recovery")                                     # exact env, frozen V5 protocol, source, baseline and reference hashes


def rfit6(job, out):
    job = dict(src=str(SRC), out=str(out), **job); jf = out.with_suffix(".job.json"); jf.write_text(json.dumps(job)); w = time.time()
    p = subprocess.run(["Rscript", str(HERE / "v6_fit.R"), str(jf)], capture_output=True, text=True)
    if p.returncode: return dict(row=job["row"], error=(p.stderr or p.stdout)[-800:])
    rec = json.loads(out.read_text()); rec["wall_seconds_total"] = time.time() - w; return rec


if __name__ == "__main__":
    gate(); v5.rfit = rfit6
    v5.recovery(Path(sys.argv[2]))
