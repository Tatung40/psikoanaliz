
"""Reuse archived synthetic diagnostic inputs and successful Python WLE; never rescore or fit."""
import json,hashlib
from pathlib import Path
root=Path("validation-output/megaIII/wle");root.mkdir(parents=True,exist_ok=True)
e=json.loads(Path("validation/global_output_batch2/WLE_FAILED_REFERENCE.json").read_text())
assert all(z["private_response_rows"]==0 and z["synthetic_formula_mismatches"]==0 for z in e["data_origin_attestation"]["verified"])
for name in ("M255_fixed","EFA_fixed"):
 for rel in ("data.csv","settings.json","evaluate_saved/parameters.csv","evaluate_saved/metadata.json","Python.json"):
  k=name+"/"+rel;s=e["files"][k]
  assert hashlib.sha256(s.encode()).hexdigest()==e["sha256"][k]
  p=root/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
(root/"PROVENANCE.json").write_text(json.dumps(dict(source="validation/global_output_batch2/WLE_FAILED_REFERENCE.json",Python_reused=True,new_scoring=0,new_item_fits=0,private_data=False)))
