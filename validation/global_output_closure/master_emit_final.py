"""Print exact actual canonical bytes after artifact archival; no calculations."""
import base64,hashlib,json
from pathlib import Path
paths=["docs/UI_TECHNICAL_NOTES.md","validation/REPRODUCIBLE_ANALYSIS_INVENTORY.json"]
paths += ["validation/global_output_closure/"+n for n in ("MASTER_INVENTORY.json","MASTER_INVENTORY.csv","MASTER_RECOVERED_CELLS.json","MASTER_EXPANDED_INVENTORY.json","MASTER_PLATFORM_SOURCE_INVENTORY.json.gz","MASTER_SOURCE_CENSUS_SUMMARY.json","MASTER_IMPORT_AUDIT.json","MASTER_PERFORMANCE.json")]
manifest={}
for name in paths:
 p=Path(name);b=p.read_bytes();manifest[name]=dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
 print("MASTER_FINAL_FILE="+json.dumps(dict(path=name,sha256=manifest[name]["sha256"],base64=base64.b64encode(b).decode())),flush=True)
Path("validation-output/master/final_audit/CANONICAL_MANIFEST.json").write_text(json.dumps(manifest,indent=2))
print("MASTER_FINAL_MANIFEST="+json.dumps(manifest),flush=True)
