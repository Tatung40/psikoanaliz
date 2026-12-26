"""Finite deterministic witnesses. Run in a new output folder with the checkout on PYTHONPATH."""
import json
import numpy as np
import pandas as pd
from core import generalizability_advanced as ga


def grid(n, j, k):
    d = pd.DataFrame(np.indices((n,j,k)).reshape(3,-1).T, columns=list("pir"))
    return d, *((d[c]-d[c].mean())/d[c].std(ddof=0) for c in "pir")


def cases():
    h = np.random.default_rng(3)
    y = np.round(50 + h.normal(size=(20,1)) + h.normal(size=(20,5)), 2)
    yield "p x i", grid(20,5,1)[0].drop(columns="r").assign(score=y.ravel())
    d,p,i,r = grid(20,5,3)
    yield "p x i x r", d.assign(score=p+.5*i+.4*r+.25*p*i+.4*p*r+.5*p*i*r)
    d,p,i,r = grid(30,5,3)
    yield "p x (i:r)", d.assign(i=d.r*5+d.i, score=p+.5*i+.4*r+.5*p*i*r)
    d,p,i,r = grid(25,1,3)
    yield "p x r", d.drop(columns="i").assign(score=p+.4*r+.5*p*r)


for j,(design,d) in enumerate(cases()):
    d.to_csv(f"g{j}.csv", index=False)
    a = ga.analyze(d,design,{c:c for c in d if c!="score"},"score",engine="REML")
    s = a["settings"]
    b = s["boundary_variance_audit"]
    obj = dict(design=design, status=a["status"], variance=a["variance"].Variance.to_dict(),
               audit=b, coefficients=a["g"].loc["p"].tolist(), mean=s["model_mean"],
               mean_variance=s.get("model_mean_variance",s["convergence"].get("intercept_variance",0)*s["score_scale"]**2),
               logLik=s["convergence"]["logLik"], versions=s["convergence"]["versions"])
    with open(f"g{j}.json", "x") as stream:
        json.dump(obj,stream,default=float)
    print(design, obj["status"], b, flush=True)
