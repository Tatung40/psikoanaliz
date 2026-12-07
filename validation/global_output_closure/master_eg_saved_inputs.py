"""Copy only actual first completed draw per design; zero RNG/estimation/gating."""
import base64,hashlib,json
from pathlib import Path
import numpy as np
root=Path("validation-output/master/eg_saved_source");out=Path("validation-output/master/eg_saved_inputs");out.mkdir(parents=True,exist_ok=True)
m=json.loads((root/"RAW_MANIFEST.json").read_text());rows=[]
for cell in m["cells"]:
 src=root/cell["path"];assert hashlib.sha256(src.read_bytes()).hexdigest()==cell["sha256"]
 z=np.load(src);assert z["fx"].shape[0]==z["fy"].shape[0]==z["point"].shape[0]==z["SEE"].shape[0]==4300
 p=out/cell["path"];np.savez_compressed(p,fx=z["fx"][:1],fy=z["fy"][:1],point=z["point"][:1],SEE=z["SEE"][:1],truth=z["truth"])
 rows.append(dict(cell=cell["cell"],fixture=cell["fixture"],N=cell["N"],R=1,source_R=4300,source_run=47636548401,source_sha256=cell["sha256"],path=p.name,stored_draw_indices=[0],sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(out/"RAW_MANIFEST.json").write_text(json.dumps(dict(cells=rows,first_completed_draw_projection_only=True,not_coverage_dataset_replacement=True,new_random_draws=0,source_run=47636548401),indent=2))
for p in sorted(out.iterdir()):
 raw=p.read_bytes();b=base64.b64encode(raw).decode()
 for i in range(0,len(b),10000):print("MASTER_SAVED_EG_INPUT="+json.dumps(dict(path=p.name,index=i//10000,sha256=hashlib.sha256(raw).hexdigest(),data=b[i:i+10000])))
