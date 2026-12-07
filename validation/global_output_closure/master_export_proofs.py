"""Read existing R output only, no fitting/scoring/reference computation."""
import base64,hashlib,json
from pathlib import Path
import pandas as pd
root=Path("validation-output/master");r=pd.read_csv(root/"rsm/R_FINE.csv")
# All observed subset totals are mathematical reference rows, never participant scores.
r.to_json(root/"rsm/MASTER_RSM_EXAMPLES.json",orient="records",double_precision=15)
for name in ("rsm/COMPARISON.json","rsm/MASTER_RSM_EXAMPLES.json","archive/ARCHIVE_AUDIT.json"):
 p=root/name
 if p.is_file():
  b=p.read_bytes();txt=base64.b64encode(b).decode()
  for i in range(0,len(txt),10000):print("MASTER_GENERATED_CHUNK="+json.dumps(dict(path=name,index=i//10000,sha256=hashlib.sha256(b).hexdigest(),data=txt[i:i+10000])))
