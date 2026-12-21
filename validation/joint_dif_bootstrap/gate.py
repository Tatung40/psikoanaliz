"""Preflight: exact versions, frozen protocol (single ancestor commit), source hashes."""
import hashlib, json, subprocess, sys
from pathlib import Path
import numpy, scipy, mirt, pandas
pf = "validation/joint_dif_bootstrap/PROTOCOL.json"; P = json.loads(Path(pf).read_text()); bad = []
v = (sys.version.split()[0], numpy.__version__, scipy.__version__, mirt.__version__, pandas.__version__)
if v != ("3.12.14", "2.5.5", "1.18.1", "1.2.0", "3.1.2"): bad.append(f"env {v}")
c = subprocess.run(["git", "log", "--format=%H", "--", pf], capture_output=True, text=True).stdout.split()
if len(c) != 1 or subprocess.run(["git", "merge-base", "--is-ancestor", c[0], "HEAD"]).returncode: bad.append(f"protocol not frozen {c}")
bad += [f"hash {p}" for p, h in P["source_sha256"].items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
print(json.dumps(dict(env=v, protocol_commit=c, failures=bad)))
sys.exit("PREFLIGHT FAILED" if bad else 0)
