"""Freeze actual outputs and emit chunked JSON through CI logs; never fit models."""
import argparse,hashlib,json,os,sys
from pathlib import Path
def sha_text(t):return hashlib.sha256(t.encode()).hexdigest()
p=argparse.ArgumentParser();p.add_argument("--primary",type=Path,required=True);p.add_argument("--efa",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--previous",type=Path);p.add_argument("--efa-key",default="efa");a=p.parse_args()
primary=json.loads((a.primary/"EVIDENCE.json").read_text())
for n,t in primary["files"].items():assert sha_text(t)==primary["sha256"][n],n
doc={"primary":primary,"provenance":{"primary_run":46808423800,"archive_run":os.environ.get("GITHUB_RUN_ID"),"archive_head":os.environ.get("GITHUB_SHA"),"new_calibrations_in_archival_step":0}}
if a.previous:
 previous=json.loads(a.previous.read_text());previous.setdefault("archive_history",[]).append(previous["provenance"]);previous["provenance"]=doc["provenance"];doc=previous
if a.efa and a.efa.exists():
 files={}
 for f in sorted(a.efa.rglob("*")):
  if not f.is_file() or f.suffix not in (".json",".csv",".log",".txt"):continue
  if f.name in ("integration_probabilities.csv","information.csv","probabilities.csv") or f.stat().st_size>1_000_000:continue
  files[str(f.relative_to(a.efa))]=f.read_text()
 doc[a.efa_key]={"files":files,"sha256":{n:sha_text(t) for n,t in files.items()},
    "report":json.loads(files["comparison.json"]) if "comparison.json" in files else {"status":"NOT COMPLETED"},
    "execution":json.loads(files["execution.json"]) if "execution.json" in files else {"decision":"NOT EXECUTED"}}
 # Omitted dense grids/binary caches remain in the full workflow artifact.
doc["provenance"]["omitted"]="Dense node probability/information and binary files remain in full workflow artifact; raw original primary JSON retained in primary."
text=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n"
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(text)
print("MIRT_ARCHIVE_HEADER="+json.dumps({"characters":len(text),"sha256":sha_text(text),"primary_status":primary["report"]["status"],"efa":doc.get("efa",{}).get("report",{}).get("status"),"efa_precision":doc.get("efa_precision",{}).get("report",{}).get("status")}))
for i,start in enumerate(range(0,len(text),24000)):print("MIRT_ARCHIVE_PART="+json.dumps({"i":i,"text":text[start:start+24000]},ensure_ascii=False))
