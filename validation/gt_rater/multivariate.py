"""Matrix and downstream arithmetic only. No public coefficient route."""
import json
import numpy as np
from core import generalizability_advanced as ga, multivariate_reml as primary
from core import gtheory_multivariate_reml as other

data = ga.example("multivariate").reset_index(drop=True)
args = ("p","i","Dimension","score")
rows = []
for mask in ([], [0,7,18]):
    d = data.drop(index=mask)
    a = primary.multivariate(d,*args)
    b = other.fit(d,*args)
    assert b["status"] == "INTERIOR REML" and list(map(str,a["dimensions"]))==b["dimensions"]
    matrices = dict(universe=b["universe"],facet=b["item"],residual=b["residual"])
    gap = max(np.max(abs(v-a["matrices"][k])) for k,v in matrices.items())
    q = ga.composite(a)["composite"].iloc[0]
    n = a["counts"]["i"]
    U,F,E = (np.mean(matrices[k]) for k in ("universe","facet","residual"))
    error = max(abs(q["rho^2"] - U/(U+E/n)),abs(q["phi^2"] - U/(U+(E+F)/n)))
    row = dict(mask=mask, matrix_gap=float(gap), composite_gap=float(error),
               gradient=b["max_abs_gradient"], diagnostic=a["diagnostics"],
               coefficients=q[["rho^2","phi^2"]].tolist(), matrices={k:v.tolist() for k,v in matrices.items()})
    if not mask:
        mom = ga.multivariate(d,*args)["matrices"]
        row["mom_gap"] = float(max(np.max(abs(mom[k]-v)) for k,v in matrices.items()))
    row["passed"] = bool(max(gap,error,row.get("mom_gap",0))<=1e-8)
    rows.append(row)
    d.to_csv(f"mv{len(mask)}.csv",index=False)
    print(mask,gap,error,row.get("mom_gap"),flush=True)
with open("mv.json","x") as stream:
    json.dump(rows,stream,default=float)
