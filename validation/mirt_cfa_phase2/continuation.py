"""Amendment 1 continuation: each engine restarts from its own saved solution with tol 1e-10 (no cross-engine starts)."""
import json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.mirt_cfa_phase2.runner import read,dump,save_native,compare,production_fit,ROOT
def run(src,dest):
    src=Path(src);dest=Path(dest);assert not dest.exists(),"No duplicate continuation"
    dest.mkdir(parents=True)
    for n in ("data.csv","raw.csv","ids.csv","integration.csv","trace.csv"):shutil.copy(src/n,dest/n)
    cfg=read(src);cfg.update(tol=1e-10,max_iter=5000,amendment="AMENDMENT_1.md",continued_from=str(src.name));dump(dest/"settings.json",cfg)
    shutil.copy(src/"fit"/"parameters.csv",dest/"start.csv")          # R restarts from its own estimates
    prev=FitResult.from_dict(json.loads((src/"Python"/"fit.json").read_text())).model.parameters
    key="thresholds" if cfg["model"]=="GRM" else "steps"
    start={"discrimination":np.asarray(prev["discrimination"]),key:np.asarray(prev[key])}
    r=subprocess.Popen(["Rscript",str(ROOT/"validation/mirt_cfa_phase1/reference.R"),str(dest),"fit"],stdout=(dest/"R_stdout.log").open("w"),stderr=(dest/"R_stderr.log").open("w"))
    t=time.monotonic();raw=pd.read_csv(dest/"raw.csv");ids=pd.read_csv(dest/"ids.csv").ID.tolist();raw.index=ids
    f=production_fit(raw,cfg["model"],cfg["pattern"],correlated=True,n_quadpts=cfg["n_quadpts"],max_iter=5000,tol=1e-10,start_values=start)
    (dest/"Python").mkdir();(dest/"Python"/"fit.json").write_text(json.dumps(f["fit"].to_dict(include_standard_errors=False),indent=2)+"\n")
    save_native(dest/"Python",f["fit"],f["coded"].to_numpy(),ids,cfg)
    dump(dest/"Python"/"execution.json",dict(status="EXECUTED",attempted=1,calibrations=1,seconds=time.monotonic()-t,continuation=True))
    r.wait();assert r.returncode==0,(dest/"R_stderr.log").read_text()[-2000:]
    return compare(dest)
if __name__=="__main__":
    res=run(sys.argv[1],sys.argv[2]);print(json.dumps({k:(v["status"],v["max_absolute"]) for k,v in res["checks"].items()}),res["status"])
