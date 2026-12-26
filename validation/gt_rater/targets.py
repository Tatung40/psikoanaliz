"""Use retained components only. Never rerun calibration."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from core.generalizability_advanced import d_study, phi_cut

dense = json.loads(Path("dense.json").read_text())
rows = []
for j,ref in enumerate(dense):
    fit = json.loads(Path(f"g{j}.json").read_text())
    var = pd.Series(fit["variance"])
    d = pd.read_csv(f"g{j}.csv")
    counts = {c:d[c].nunique() for c in d if c!="score"}
    if j==2:
        counts["i"] //= counts["r"]
    a = dict(status=fit["status"],settings=dict(design=fit["design"],boundary_variance_audit=fit["audit"]),
             counts=counts,variance=var.to_frame("coefficient_variance"))
    target = {f:([n] if f=="p" or j in (1,2) else [1,n]) for f,n in counts.items()}
    t = d_study(a,target)
    points = t[["rho^2","phi^2"]].values
    one = dict(points=points.tolist())
    if j==3:
        one["icc_gap"] = float(abs(points.ravel()-ref["icc"]).max())
        assert one["icc_gap"]<1e-5
    if j==0:
        u,_,e = ref["oneway"]
        one["G_gap"] = float(abs(points[:,0]-u/(u+e/np.array([1,5]))).max())
        assert one["G_gap"]<1e-5
    if j!=3:
        U,A = t.iloc[-1][["universe","absolute_error"]]
        m = fit["mean"]
        spread = fit["mean_variance"]
        one["cut"] = [dict(distance=h,plugin=phi_cut(U,A,m,m+h),
                           adjusted=phi_cut(U,A,m,m+h,spread)) for h in (0.,2.)]
    rows.append(one)
Path("targets.json").write_text(json.dumps(rows,indent=2))
