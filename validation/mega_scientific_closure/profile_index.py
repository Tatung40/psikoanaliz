import base64,hashlib,json,zlib
from pathlib import Path
root=Path("validation/mega_scientific_closure");old=json.loads((root/"U_ORIGINAL_RAW.json").read_text());new=json.loads((root/"U_RECOVERED_RAW.json").read_text());records={}
for name,p in old["profiles"].items():
 item=(new["files"].get(name+"/CONFIG.json")if name in("partial_PCM_ML","partial_NRM_ML")else p["files"].get("CONFIG.json"))
 if item is None:continue
 b=zlib.decompress(base64.b64decode(item["zlib_base64"]));assert hashlib.sha256(b).hexdigest()==item["sha256"]
 c=json.loads(b);records[name]={k:c[k]for k in("case","N","J","n_categories","settings","labels","estimation","design","form")}
index=dict(source="Exact CONFIG.json bytes from completed actual native/R references, no calculations",profiles=records)
print("MEGA_PROFILE_INDEX="+json.dumps(index,separators=(",",":")))
