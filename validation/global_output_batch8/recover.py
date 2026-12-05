"""Cached artifacts only. Preserve exact raw bytes; never fit/score/run R."""
import base64,hashlib,json,zlib
from pathlib import Path
models={};manifest={}
for name in("Rasch","2PL"):
 comp=json.loads(next(Path("comparisons").rglob(name+"/COMPARISON.json")).read_text())
 row={k:v for k,v in comp.items()if k not in("Python","R")}
 for side in("Python","R"):
  if side in comp:row[side]={k:v for k,v in comp[side].items()if k not in("information","covariance","probability")}
 models[name]=row
 paths=list(Path("raw").rglob(name+"/Python.json"));assert len(paths)==1
 folder=paths[0].parent;files={}
 for p in sorted(folder.rglob("*")):
  if not p.is_file()or p.name=="data.csv":continue
  b=p.read_bytes();files[str(p.relative_to(folder))]=dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),zlib_base64=base64.b64encode(zlib.compress(b,9)).decode())
 pack=dict(model=name,source_run=47529490943,files=files);s=json.dumps(pack,separators=(",",":"));manifest[name]=dict(file="RAW_"+name+".json",sha256=hashlib.sha256(s.encode()).hexdigest())
 print("B8_RAW_"+name+"="+s)
 if name=="2PL":
  diag=json.loads((folder/"REFINEMENT.json").read_text())if(folder/"REFINEMENT.json").is_file()else{}
  if diag.get("applied")and diag["seconds"]>10:models[name].update(passed=False,error="Prospective continuation runtime gate failed")
  models[name]["continuation"]=diag
print("B8_EVIDENCE="+json.dumps(dict(schema=1,baseline="75d33037ecd667cbfb2f158736a245d422c5b039",protocol="404378bb6679cdbbb7727b43a0bc03053a29ab82",source="61ec0ef14f37117fdaa04a8429bf06d00424b2a4",source_run=47529490943,models=models,new_item_calibrations=0,Monte_Carlo=0),separators=(",",":")))
print("B8_MANIFEST="+json.dumps(manifest,separators=(",",":")))
