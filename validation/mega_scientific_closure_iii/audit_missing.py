
"""Read saved unsuccessful profile metadata, no fitting, scoring or information evaluation."""
import json
from pathlib import Path
root=Path("validation-output/mega/univariate");out={}
for name in ("partial_GPCM_ML","partial_3PL_ML"):
 d=root/name;r={"files":[p.name for p in d.iterdir()if p.is_file()]}
 for key in ("config.json","settings.json","NATIVE_EXECUTION.json","NATIVE.json","native.json","CONFIG.json"):
  p=d/key
  if p.exists():
   x=json.loads(p.read_text())
   if "EXECUTION" in key:r[key]=x
   elif "config" in key.lower()or"settings"in key:r[key]=x
   else:r[key+"_keys"]=list(x)if isinstance(x,dict)else"type:"+type(x).__name__
 out[name]=r
p=Path("validation-output/megaIII");p.mkdir(parents=True,exist_ok=True)
(p/"MISSING_ARCHIVE_AUDIT.json").write_text(json.dumps(out,indent=2));print("MEGAIII_MISSING_AUDIT="+json.dumps(out))
