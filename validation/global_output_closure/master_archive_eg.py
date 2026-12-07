"""Cached aggregate recovery only; never resample or recompute decisions."""
import base64,hashlib,json
from pathlib import Path
root=Path("validation-output/master/eg_cached")
for name in ("DECISION.json","RAW_MANIFEST.json"):
 p=root/name;raw=p.read_bytes();d=json.loads(raw)
 if name=="DECISION.json":
  assert d["passed"] and len(d["cells"])==4 and all(len(c["endpoints"])==21 for c in d["cells"])
  print("MASTER_EG_RECOVERY="+json.dumps(dict(passed=d["passed"],dataset_pairs=d["dataset_pairs"],CPU_seconds=d["CPU_seconds"],gate_CPU_seconds=d["gate_CPU_seconds"])))
 b=base64.b64encode(raw).decode()
 for i in range(0,len(b),10000):print("MASTER_EG_ARCHIVE_CHUNK="+json.dumps(dict(path=name,index=i//10000,sha256=hashlib.sha256(raw).hexdigest(),data=b[i:i+10000])))
