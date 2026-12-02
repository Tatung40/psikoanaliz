"""Final registered native-R acceleration probe; never refits Python."""
import argparse,json,os,shutil,time,traceback,hashlib
from pathlib import Path
import pandas as pd
from mirt.results.fit_result import FitResult
from validation.mirt_numerical_closure.runner import rrun
from validation.mirt_cfa_phase2 import runner as H
ROOT=Path(__file__).resolve().parents[2]
def run(cache,out):
 a=json.loads((cache/"EVIDENCE.json").read_text())
 for n,t in a["files"].items():assert hashlib.sha256(t.encode()).hexdigest()==a["sha256"][n],n
 out.mkdir(parents=True,exist_ok=False);folder=out/"NRM";folder.mkdir()
 for n in ("settings.json","data.csv","ids.csv","integration.csv","trace.csv","NOMINAL_PREFLIGHT_PASS.json","Python/fit.json"):
  p=folder/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(a["files"]["NRM/"+n])
 report={"status":"NOT COMPLETED","Python_calibrations":0,"R_calibration_attempts":0,
 "protocol_sha256":H.digest(ROOT/"validation/mirt_numerical_closure/NRM_ACCELERATION_AMENDMENT.md"),
 "source_head":os.environ.get("GITHUB_SHA"),"run_id":os.environ.get("GITHUB_RUN_ID")}
 began=time.monotonic()
 try:
  rrun([ROOT/"validation/mirt_numerical_closure/nominal_ramsay.R",folder,"fit",ROOT],folder/"ramsay_logs",600)
  shutil.copytree(folder/"nominal_ramsay_fit",folder/"fit")
  f=FitResult.from_dict(json.loads((folder/"Python/fit.json").read_text()))
  cfg=H.read(folder);x=pd.read_csv(folder/"data.csv").to_numpy();ids=pd.read_csv(folder/"ids.csv").ID.tolist()
  H.save_native(folder/"Python",f,x,ids,cfg)
  report["comparison"]=H.compare(folder)
  report["status"]=report["comparison"]["status"]
 except Exception:report.update(status="FAIL / PRESERVED",error=traceback.format_exc())
 report["R_calibration_attempts"]=int((folder/"nominal_ramsay_fit/CALIBRATION_ATTEMPTED").exists())
 report["seconds"]=time.monotonic()-began;H.dump(out/"REPORT.json",report)
 files={str(p.relative_to(out)):p.read_text() for p in sorted(out.rglob("*")) if p.is_file() and p.suffix in (".json",".csv",".log",".txt") and p.stat().st_size<1_000_000 and p.name not in ("integration_probabilities.csv","probabilities.csv","information.csv")}
 doc={"report":report,"files":files,"sha256":{n:hashlib.sha256(t.encode()).hexdigest() for n,t in files.items()}}
 text=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n";(out/"EVIDENCE.json").write_text(text)
 print("MIRT_RAMSAY_HEADER="+json.dumps({"status":report["status"],"sha256":hashlib.sha256(text.encode()).hexdigest(),"characters":len(text)}))
 for i,start in enumerate(range(0,len(text),24000)):print("MIRT_RAMSAY_PART="+json.dumps({"i":i,"text":text[start:start+24000]},ensure_ascii=False))
 return report
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.cache,a.out)
