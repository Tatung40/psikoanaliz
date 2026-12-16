"""Read withdrawn (rights-unverified) evidence from git history by exact blob id; both digests are verified."""
import hashlib, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "validation/r_mirt_phase2/evidence/LSAT6_WITHDRAWN.json"


def read(path):
    m = json.loads(MANIFEST.read_text()); rec = m["files"][path]
    get = lambda: subprocess.run(["git", "cat-file", "blob", rec["git_blob"]], cwd=ROOT, capture_output=True)
    out = get()
    if out.returncode:  # shallow CI checkout: fetch the pinned main commit that holds the blob (no history rewrite)
        subprocess.run(["git", "fetch", "-q", "--no-tags", "--depth=1", "origin", m["history_commit"]], cwd=ROOT, capture_output=True, timeout=120)
        out = get()
    if out.returncode:
        raise FileNotFoundError(f"withdrawn evidence blob {rec['git_blob']} unavailable; fetch {m['history_commit']}")
    data = out.stdout
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == rec["git_blob"]
    assert hashlib.sha256(data).hexdigest() == rec["sha256"]
    return data
