import base64,hashlib,json,zlib
from pathlib import Path
root=Path("raw")
manifest={}
for p in sorted(root.rglob("*")):
 if not p.is_file():continue
 b=p.read_bytes();manifest[str(p.relative_to(root))]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
print("MEGA_MASKED_MANIFEST="+json.dumps(dict(source_run=47539238834,artifact=15941109343,files=manifest),separators=(",",":")))
for parent in sorted(root.rglob("settings.json")):
 d=parent.parent
 if not (d/"Python.json").is_file():continue
 files={}
 for p in sorted(d.rglob("*")):
  if not p.is_file()or p.name=="data.csv":continue
  b=p.read_bytes();files[str(p.relative_to(d))]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),zlib_base64=base64.b64encode(zlib.compress(b,9)).decode())
 key=d.parent.name
 print("MEGA_MASKED_RAW_"+key+"="+json.dumps(dict(source_run=47539238834,profile=key,files=files),separators=(",",":")))
for p in sorted(Path("comparison").rglob("COMPARISON.json")):
 data=json.loads(p.read_text())
 if "models"in data:
  print("MEGA_MASKED_PROOF="+json.dumps(data,separators=(",",":")))
