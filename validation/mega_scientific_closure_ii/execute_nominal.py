"""One total900s attempt including native preflight, zero item calibration."""
import json,subprocess,sys,time,traceback
from pathlib import Path
d=Path("validation-output/megaII/NRM");d.mkdir(parents=True,exist_ok=True)
if(d/"EXECUTION.json").exists():raise RuntimeError("Duplicate experiment refused")
start=time.perf_counter();rec=dict(attempt=1,new_item_calibrations=0,Monte_Carlo=0,R_started=False)
try:
 subprocess.run([sys.executable,"validation/mega_scientific_closure_ii/prepare_nominal.py",str(d)],timeout=899.4,check=True)
 P=json.loads((d/"Python.json").read_text());assert P.get("preflight"),P.get("error","Native stationarity/PD/conditioning/stability gate failed")
 rec["R_started"]=True
 with(d/"R_REFERENCE.log").open("w")as log:subprocess.run(["Rscript","validation/mega_scientific_closure_ii/nominal_reference.R",str(d),"NRM"],timeout=max(.1,899.4-(time.perf_counter()-start)),stdout=log,stderr=subprocess.STDOUT,check=True)
 rec["status"]="EXECUTED"
except Exception:rec.update(status="FAILED_OR_NOT_EXECUTED",error=traceback.format_exc())
rec["reader_initial_seconds"]=.568141632;rec["total_seconds"]=time.perf_counter()-start+.568141632;(d/"EXECUTION.json").write_text(json.dumps(rec,indent=2)+"\n");print("MEGAII_A_EXECUTION="+json.dumps(rec))
