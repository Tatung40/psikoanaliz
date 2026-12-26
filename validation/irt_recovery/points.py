"""Python half of the 43 paired checks. Each record is written once."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from core import irt_observed_binary as binary, irt_observed_polytomous as poly
from core import irt_modal_completion as bm, irt_polytomous_modal_completion as pm
from core.irt_masked_univariate import curvature, observed_EAP, fit_partial


def fit(d):
    meta = json.loads((d/"meta.json").read_text())
    assert hashlib.sha256((d/"x").read_bytes()).hexdigest() == meta["source"]
    x = np.loadtxt(d/"x",delimiter=",")
    x[x == -1] = np.nan
    assert hashlib.sha256(x.tobytes()).hexdigest() == meta["fingerprint"]
    names = [f"I{j}" for j in range(x.shape[1])]
    m = meta["model"]
    opts = dict(natural=True) if meta["natural"] else {}
    c = meta["C"] if meta["C"] > 2 else None
    if np.isnan(x).any():
        out = fit_partial(x,model=m.split("_")[0],items=names,estimation=meta["estimation"],
                          common_discrimination=m=="1PL_common",n_categories=c,**poly.SETTINGS,**opts)
    elif c:
        out = poly.fit_numeric(x,m,c,names,**opts)
    else:
        out = binary.fit_numeric(x,m,meta["estimation"],names,**opts)
    return x, names, out


def run(d, stage):
    start = time.process_time()
    x, names, out = fit(d)
    result = curvature(out,x,names)
    tables = result["tables"]
    first = next(iter(tables.values()))
    v = first["Kestirim"].to_numpy()
    if out.n_categories:
        e = poly.Engine(x,out.model,out.n_categories)
        _,g,I = e(v,True)
    else:
        e = binary.Engine(x,out.masked_profile["case"],out.estimation)
        _,_,g,I = e(v,True)
    boundary = np.flatnonzero((e.kind==2)&(v==0)) if out.model=="3PL" else np.array([],int)
    cov = tables.get("Ortak_Kovaryans")
    assert (cov is None) == bool(len(boundary))
    V = None if cov is None else cov.iloc[:,1:].to_numpy()
    r = dict(parameters=v.tolist(),names=first["Parametre"].tolist(),score=g.tolist(),
             diagnostics=result["metadata"],iterations=int(out.fit.n_iterations),converged=bool(out.fit.converged),
             profile=out.masked_profile,boundary=boundary.tolist(),SE=None if V is None else np.sqrt(V.diagonal()).tolist(),
             cov=None if V is None else V.tolist(),curvature=float(np.linalg.eigvalsh(np.delete(np.delete(I,boundary,0),boundary,1))[0]),
             calibration_cpu=time.process_time()-start)
    if stage:
        return r
    np.savetxt(d/"est",v,fmt="%.17g")
    scores = {"EAP":observed_EAP(out,x)}
    for method in ("MAP","MLE","WLE"):
        scores[method] = (pm if out.n_categories else bm).person_scores(out,x,method=method)
    np.savetxt(d/"people",np.column_stack([f[k] for f in scores.values() for k in ("Yetenek (θ)","SH (θ)")]),
               fmt="%.17g",delimiter=",")
    r["counts"] = {k:f["Durum"].value_counts().to_dict() for k,f in scores.items()}
    r["cpu"] = time.process_time()-start
    return r


if __name__ == "__main__":
    stage = sys.argv[2]=="stage"
    for d in sorted(Path(sys.argv[1]).iterdir()):
        if not d.is_dir() or (stage and not d.name.startswith("rep_")):
            continue
        with (d/("stage.json" if stage else "python.json")).open("x",encoding="utf8") as stream:
            try:
                result = run(d,stage)
            except Exception as exc:
                result = {"error":repr(exc)}
            json.dump(result,stream,ensure_ascii=False,allow_nan=False,default=float)
            print(d.name,result.get("error","ok"),flush=True)
