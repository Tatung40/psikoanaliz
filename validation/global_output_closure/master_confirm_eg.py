"""Execute fixed preregistered confirmation only; no interim acceptance or fitting."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from validation.global_output_closure.master_eg import generate,OUT
start=time.process_time();out=OUT/"confirmation";out.mkdir(parents=True,exist_ok=True)
claim=out/"CLAIM.json"
if claim.exists():raise SystemExit("Existing claim: never replace/refit/regenerate completed confirmation.")
claim.write_text(json.dumps(dict(R=4300,designs=4,stream=1,seed_root=[20261206,701],start="durable claim before dataset sampling")))
cells=generate(4300,1)
meta=[]
for c in cells:
 name=out/("cell"+str(c["cell"])+".npz");np.savez_compressed(name,fx=c["fx"],fy=c["fy"],point=c["point"],SEE=c["SEE"],truth=c["truth"])
 meta.append(dict(cell=c["cell"],fixture=c["fixture"],N=c["N"],R=4300,path=name.name,sha256=hashlib.sha256(name.read_bytes()).hexdigest()))
(out/"RAW_MANIFEST.json").write_text(json.dumps(dict(cells=meta,CPU_seconds=time.process_time()-start,new_dataset_pairs=17200,calibrations=0,bootstrap=0),indent=2))
print("MASTER_EG_CONFIRM_RAW="+json.dumps(dict(cells=4,dataset_pairs=17200,CPU_seconds=time.process_time()-start)))
