import hashlib,json
from pathlib import Path
root=Path("validation-output/master/gt");root.mkdir(parents=True,exist_ok=True)
e=json.loads(Path("validation/gtheory_advanced/evidence.json").read_text())
for case in (4,9):
 old="test_independent_r_reml_mappin"+str(case);d=root/str(case);d.mkdir(exist_ok=True)
 for src,dest in (("normalized.csv","data.csv"),("reference/variance.csv","variance.csv"),("reference/fit.csv","fit.csv")):
  entry=next(x for x in e["files"]if x["path"]==old+"/"+src)
  assert hashlib.sha256(entry["content"].encode()).hexdigest()==entry["sha256"]
  (d/dest).write_text(entry["content"])
