"""V2 preflight: exact versions, protocol and seed manifest frozen in one ancestor commit, critical-source hashes. No draw."""
import hashlib, json, subprocess, sys
from pathlib import Path
import numpy, scipy, mirt, pandas
pf = Path("validation/joint_dif_bootstrap/PROTOCOL_V2.json"); P = json.loads(pf.read_text()); bad = []
v = (sys.version.split()[0], numpy.__version__, scipy.__version__, mirt.__version__, pandas.__version__)
if v != tuple(P["environment"].values()): bad.append(f"env {v}")
for f in (pf, Path(P["seed_manifest"])):
    c = subprocess.run(["git", "log", "--format=%H", "--", str(f)], capture_output=True, text=True).stdout.split()
    if len(c) != 1 or subprocess.run(["git", "merge-base", "--is-ancestor", c[0], "HEAD"]).returncode: bad.append(f"{f} not frozen {c}")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad += [f"hash {p}" for p, h in P["source_sha256"].items() if sha(p) != h]
if sha(P["seed_manifest"]) != P["seed_manifest_sha256"]: bad.append("seed manifest hash")
if Path(P["output_path"]).exists(): bad.append("output path already exists (append-only, never reused)")
print(json.dumps(dict(env=v, failures=bad))); sys.exit("PREFLIGHT FAILED" if bad else 0)
