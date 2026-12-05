"""Cached-only exact-byte archive and compact summaries; no numeric recomputation."""
import base64,hashlib,json,sys,zlib
from pathlib import Path
root=Path(sys.argv[1]);name=sys.argv[2];files={}
for p in sorted(root.rglob("*")):
 if p.is_file():
  b=p.read_bytes();files[str(p.relative_to(root))]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),zlib_base64=base64.b64encode(zlib.compress(b,9)).decode())
archive=dict(schema=1,raw_persisted_before_comparison=True,files=files)
out=Path("validation-output/megaII")/(name+"_RAW.json");out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(archive,separators=(",",":"))+"\n")
print("MEGAII_ARCHIVE_FILE="+json.dumps(dict(path=str(out),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest())))
# Chunk all output; never repeat the previous enormous single-line stdout.
b64=base64.b64encode(out.read_bytes()).decode()
for i in range(0,len(b64),12000):print("MEGAII_ARCHIVE_CHUNK="+json.dumps(dict(name=name,index=i//12000,data=b64[i:i+12000]),separators=(",",":")))
