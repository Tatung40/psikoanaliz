"""Compare each row, including all planned Holm adjustments."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from core.dif_extended import analyze

source = json.loads(Path("validation/dif_classical_r/PROTOCOL.json").read_text())["data"]
frames = []
for kind in ("binary","ordinal"):
    spec = source[kind]
    assert hashlib.sha256(Path(spec["path"]).read_bytes()).hexdigest()==spec["sha256"]
    f = pd.read_csv(spec["path"])
    items = list(f.columns[1:5])
    idx = np.arange(len(f))
    f["g"],f["u"],f["v"] = idx%3,idx%5,idx%7
    for adjust in ([],["u","v"]):
        methods = ([] if adjust else ["CMH"])+["LR"]+(["Rasch"] if kind=="binary" else [])
        frames.append(analyze(f,items[:3],items[3:],["g"],adjust=adjust,methods=methods))

got = pd.concat(frames,ignore_index=True)
ref = pd.read_csv("reference.csv")
assert len(got)==len(ref)==16
errors = []
for key in ["statistic","df","delta_R2","p","holm"]:
    for i,(x,y) in enumerate(zip(got[key],ref[key])):
        method = got.method[i]
        if key=="delta_R2" and method not in ("logit","ordinal"):
            assert pd.isna(x) and pd.isna(y)
            continue
        assert np.isfinite(x) and np.isfinite(y)
        tol = {"statistic":{"CMH":1e-10,"ordinal":1e-3}.get(method,1e-6),
               "df":0,"p":1e-9+1e-6*y,"holm":1e-9+1e-6*y,
               "delta_R2":1e-5 if method=="ordinal" else 1e-6}[key]
        errors.append(dict(row=i,method=method,output=key,python=x,r=y,absolute=abs(x-y),
                           relative=abs(x-y)/abs(y) if y else None,tolerance=tol,passed=abs(x-y)<=tol))
out = pd.DataFrame(errors)
out.to_csv("dif_errors.csv",index=False)
print(out.groupby(["method","output"])[["absolute","relative"]].max().to_string())
print(out[~out.passed].to_string(index=False))
assert out.passed.all()
