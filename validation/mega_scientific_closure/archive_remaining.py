import base64,hashlib,json,zlib
from pathlib import Path
for group,root in(("LINK",Path("validation-output/mega/link")),("RECOVERED_U",Path("validation-output/mega/univariate"))):
 files={}
 for p in sorted(root.rglob("*")):
  if not p.is_file()or p.name=="data.csv"or(group=="RECOVERED_U"and not any(k in p.parts for k in("partial_PCM_ML","partial_NRM_ML"))):continue
  b=p.read_bytes();files[str(p.relative_to(root))]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),zlib_base64=base64.b64encode(zlib.compress(b,9)).decode())
 print("MEGA_FINAL_"+group+"_RAW="+json.dumps(dict(source_run=47543651987,files=files),separators=(",",":")))
 if group=="LINK"and(root/"COMPARISON.json").is_file():print("MEGA_FINAL_LINK_PROOF="+(root/"COMPARISON.json").read_text().replace("\n",""))
