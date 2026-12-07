"""Read actual failure/calibration state only; no recomputation and no row output."""
import json
from pathlib import Path
d=Path("validation-output/master/second_mfrm_pilot");out={}
for name in("NATIVE_CALIBRATION_RAW.json","R_CALIBRATION_RAW.json","R_FAILURE.json","R_RAW.json"):
 p=d/name
 if p.is_file():
  z=json.loads(p.read_text());out[name]={k:z[k]for k in("error","CPU_seconds","termination","optimizer_success","message","R_message","passed","gates","logLik")if k in z}
print("SECOND_MFRM_CACHED_STATE="+json.dumps(out),flush=True)
