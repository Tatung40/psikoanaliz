"""Exact reversible scalar-only source amendment; historical pins remain immutable."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PROOF=ROOT/"validation/global_output_closure/MASTER_DIF_SCALAR_SOURCE_AMENDMENT.json"
BASELINE="33b88e528f09dd6616662406acb967eee29d5602"
CURRENT="cb80526eea15dc26fc8eb7954c0e7a5f793199d1"
def blob(raw):return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def restore_approved_dif(raw):
 p=json.loads(PROOF.read_text())
 assert p["path"]=="core/dif_classical.py" and p["from_git_blob"]==BASELINE and p["to_git_blob"]==CURRENT
 assert p["mathematical_estimand_unchanged"] and not p["historical_hashes_rewritten"]
 assert blob(raw)==CURRENT and hashlib.sha256(raw).hexdigest()==p["to_sha256"],"Unapproved DIF source bytes"
 text=raw.decode("utf-8")
 for change in reversed(p["replacements"]):
  assert text.count(change["new"])==1,"Ambiguous scalar amendment"
  text=text.replace(change["new"],change["old"],1)
 restored=text.encode("utf-8")
 assert blob(restored)==BASELINE and hashlib.sha256(restored).hexdigest()==p["from_sha256"],"Non-scalar source change"
 return restored
