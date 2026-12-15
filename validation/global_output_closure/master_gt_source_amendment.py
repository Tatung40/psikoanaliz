"""Exact reversible GT archive compatibility; no wildcard or statistical recomputation."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PROOF=ROOT/"validation/global_output_closure/MASTER_GT_SOURCE_AMENDMENT.json"
def scoped_source_matches(name,pinned,raw):
 from validation.gtheory_designs.source_view import restore
 try:raw=restore(name,raw)
 except (ValueError,KeyError,UnicodeError):return False
 actual=hashlib.sha256(raw).hexdigest()
 if actual==pinned:return True
 try:
  document=json.loads(PROOF.read_text());entry=document["source_files"][name]
  if name not in("core/generalizability_advanced.py","validation/gtheory_advanced/archive.py","tests/test_gtheory_advanced.py")or entry["from_sha256"]!=pinned or entry["to_sha256"]!=actual:return False
  text=raw.decode("utf-8")
  for change in reversed(entry["replacements"]):
   if text.count(change["new"])!=1:return False
   text=text.replace(change["new"],change["old"],1)
  return hashlib.sha256(text.encode()).hexdigest()==pinned
 except (OSError,ValueError,KeyError,UnicodeError):return False
