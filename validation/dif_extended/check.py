"""Compare each row, including all planned Holm adjustments."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from core.dif_extended import analyze

source = json.loads(Path("validation/dif_classical_r/PROTOCOL.json").read_text())["data"]
frames = []
latent_jobs = []
for kind in ("binary","ordinal"):
    spec = source[kind]
    assert hashlib.sha256(Path(spec["path"]).read_bytes()).hexdigest()==spec["sha256"]
    f = pd.read_csv(spec["path"])
    items = list(f.columns[1:5])
    idx = np.arange(len(f))
    f["g"],f["u"],f["v"] = idx%3,idx%5,idx%7
    for adjust in ([],["u","v"]):
        methods = ([] if adjust else ["CMH"])+["LR"]
        classical = analyze(f,items[:3],items[3:],["g"],adjust=adjust,methods=methods)
        frames.append(classical)
        if kind=="binary":
            latent_jobs.append((len(frames),f.copy(),items,adjust))
            frames.append(pd.DataFrame([dict(method="MG-Rasch" if not adjust else "MIMIC")]))
got = pd.concat(frames,ignore_index=True)
ref = pd.read_csv("reference.csv")
# Classical values survive even if latent estimation fails. Holm awaits the full family.
classical_errors = []
for i in got.index[got.statistic.notna()]:
    for key in ("statistic","df","delta_R2","p"):
        x,y=got.at[i,key],ref.at[i,key]
        if key=="delta_R2" and got.at[i,"method"]=="CMH":
            assert pd.isna(x) and pd.isna(y)
            continue
        tol = ({"CMH":1e-10,"ordinal":1e-3}.get(got.at[i,"method"],1e-6)
               if key=="statistic" else 0 if key=="df" else
               1e-9+1e-6*y if key=="p" else
               1e-5 if got.at[i,"method"]=="ordinal" else 1e-6)
        classical_errors.append(dict(row=i,output=key,python=x,r=y,absolute=abs(x-y),
                                    relative=abs(x-y)/abs(y) if y else None,
                                    tolerance=tol,passed=bool(np.isfinite(x) and abs(x-y)<=tol)))
classical_errors = [{key: value.item() if isinstance(value,np.generic) else value
                     for key,value in record.items()} for record in classical_errors]
pd.DataFrame(classical_errors).to_csv("classical_errors.csv",index=False)
print("CLASSICAL_COMPARISONS",json.dumps(classical_errors),flush=True)
failures=[]
for index,f,items,adjust in latent_jobs:
    try:
        frames[index]=analyze(f,items[:3],items[3:],["g"],adjust=adjust,methods=["Rasch"])
    except Exception as exc:
        failures.append(dict(adjusted=bool(adjust),error=repr(exc)))
Path("latent_outcomes.json").write_text(json.dumps(failures))
assert not failures, failures
# Reconstitute original planned families, including every latent member.
for start,stop in ((0,2),(2,4),(4,5),(5,6)):
    family=pd.concat(frames[start:stop],ignore_index=True)
    from statsmodels.stats.multitest import multipletests
    family["holm"]=multipletests(family.p,method="holm")[1]
    frames[start]=family
    for k in range(start+1,stop):
        frames[k]=pd.DataFrame()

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
