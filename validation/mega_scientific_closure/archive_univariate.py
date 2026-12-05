import base64,hashlib,json,zlib
from pathlib import Path
root=Path("validation-output/mega/univariate")
for d in sorted(root.iterdir()):
 if not d.is_dir():continue
 files={}
 for p in sorted(d.rglob("*")):
  if not p.is_file()or p.name=="data.csv":continue
  b=p.read_bytes();files[str(p.relative_to(d))]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),zlib_base64=base64.b64encode(zlib.compress(b,9)).decode())
 print("MEGA_UNIV_RAW_"+d.name+"="+json.dumps(dict(source_run=47541868939,files=files),separators=(",",":")))
models={}
for p in root.rglob("COMPARISON.json"):
 if p.parent==root:continue
 models[p.parent.name]=json.loads(p.read_text())
print("MEGA_UNIV_PROOF="+json.dumps(dict(source_run=47541868939,models=models),separators=(",",":")))
