"""One bounded fixed-center profile reference. Never recalibrates."""
import json,sys,time,subprocess,traceback,hashlib
from pathlib import Path
root=Path(sys.argv[1]);name=sys.argv[2];d=root/name;d.mkdir(parents=True,exist_ok=True);started=time.monotonic()
record=dict(model=name,budget_seconds=900,new_item_calibrations=0,Monte_Carlo=0,protocol_sha256=hashlib.sha256(Path(__file__).with_name("PROTOCOL.json").read_bytes()).hexdigest())
def run(command,label):
 remaining=900-(time.monotonic()-started)
 if remaining<=0:raise TimeoutError("Per-profile900second budget exhausted")
 with(d/(label+"_stdout.txt")).open("w")as out,(d/(label+"_stderr.txt")).open("w")as err:
  p=subprocess.run(command,stdout=out,stderr=err,timeout=remaining)
 record[label+"_returncode"]=p.returncode
 if p.returncode:raise RuntimeError(label+" returned "+str(p.returncode))
try:
 run([sys.executable,"validation/global_output_batch6/prepare.py",str(root),name],"native")
 native=json.loads((d/"Python.json").read_text())
 if native["preflight"]:run(["Rscript","validation/global_output_batch6/reference.R",str(root),name],"R")
 else:record["refusal"]="Native archived-center stationarity/identity/conditioning prerequisite failed; no R/no refit"
except Exception as e:
 record.update(error=type(e).__name__+": "+str(e),timeout=isinstance(e,(TimeoutError,subprocess.TimeoutExpired)))
 (d/"execution_error.txt").write_text(traceback.format_exc())
record["total_seconds"]=time.monotonic()-started
(d/"EXECUTION.json").write_text(json.dumps(record,indent=2,allow_nan=False))
print("B6_EXECUTION="+json.dumps(record))
