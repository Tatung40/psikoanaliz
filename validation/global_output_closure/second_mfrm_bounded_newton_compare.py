import json
from pathlib import Path
d=Path("validation-output/master/second_mfrm_pilot");p=json.loads((d/"R_BOUNDED_NEWTON_RAW.json").read_text());print("SECOND_MFRM_BOUNDED_NEWTON="+json.dumps(p),flush=True);assert p["passed"]
