"""Phase A (read-only): classify active coordinates of every archived 3PL/4PL joint-DIF contrast (production GH61 Python fits)."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from validation.python_mirt_dif_joint import recovery as R

SRC = Path("validation/evidence/python_mirt_dif_joint_305/baseline")
GENUINE = {("c", 0): "lower c=0 (probability boundary)", ("u", 1): "upper u=1 (probability boundary)"}
TOL = 1e-6


def classify(L, x):
    ll, g = L(x); n = L.n; lo, hi = L.bounds[:, 0], L.bounds[:, 1]; out = []
    d = R.diagnostics(L, x)
    for i, k in enumerate(L.keys):
        side = 0 if abs(x[i] - lo[i]) <= TOL else 1 if abs(hi[i] - x[i]) <= TOL else None
        if side is None: continue
        val = lo[i] if side == 0 else hi[i]; kind = k[0]
        h = 1e-4 * max(1., abs(x[i])); y = x.copy(); y[i] += h if side == 0 else -h       # one-sided step into the box
        curv = -(L(y)[1][i] - g[i]) / (h if side == 0 else -h)                                # -d2l/dx2 along the coordinate
        if d["kkt_per_person"] > 1e-5 or not d["feasible"]: cls = "numerical failure"
        elif abs(g[i]) / n <= 1e-7 and abs(curv) / n <= 1e-6: cls = "unidentified under H0 (flat at bound)"
        elif (kind, val) in (("c", 0.0), ("u", 1.0)): cls = "genuine model boundary"
        else: cls = "computational boundary"
        out.append(dict(key="/".join(map(str, k[:3])), param=kind, item=L.names[k[1]], bound=val, score_per_person=g[i] / n, curvature_per_person=curv / n, cls=cls))
    return out, d


def main(out):
    fits = pd.read_csv(SRC / "python_fits.csv", keep_default_na=False); coefs = json.loads((SRC / "python_coefficients.json").read_text())
    dif = pd.read_csv(SRC / "python_dif.csv"); res = {}
    for k in fits.index[fits.Model.isin(["3PL", "4PL"])]:
        f = fits.iloc[k]; frame = pd.read_csv(SRC / f"data_{f.Fixture}.csv")
        L = R.Likelihood(f, coefs[k], frame, engine="python", scheme="python")
        act, d = classify(L, L.x); res[int(k)] = dict(model=f.Model, kkt=d["kkt_per_person"], feasible=bool(d["feasible"]), active=act)
    rows = []
    for t in dif[dif.Model.isin(["3PL", "4PL"])].itertuples():
        sub = fits[fits.Model == t.Model]
        h1 = int(sub.index[np.isclose(sub.LogLik, t.LogLik_H1, rtol=0, atol=1e-9)][0]); h0 = int(sub.index[np.isclose(sub.LogLik, t.LogLik_H0, rtol=0, atol=1e-9)][0])
        acts = [dict(fit=nm, **a) for nm, r in (("H1", h1), ("H0", h0)) for a in res[r]["active"]]
        cls = sorted({a["cls"] for a in acts})
        tested_active = [a for a in acts if a["item"] == t.Item and a["param"] in ("a", "b")]
        rows.append(dict(Model=t.Model, Contrast=t.Contrast, Groups=t.Groups, Family=t.Family, Item=t.Item, H1=h1, H0=h0, n_active=len(acts),
                         classes=";".join(cls), tested_parameter_active=bool(tested_active),
                         active="; ".join(f"{a['fit']}:{a['item']}.{a['param']}={a['bound']:g}[{a['cls'].split()[0]}]" for a in acts)))
    T = pd.DataFrame(rows); out.mkdir(parents=True, exist_ok=True); T.to_csv(out / "phase_a_contrasts.csv", index=False)
    (out / "phase_a_fits.json").write_text(json.dumps(res, indent=1))
    summ = T.groupby("Model").agg(contrasts=("Item", "size"), boundary=("n_active", lambda v: int((v > 0).sum())),
                                  tested_parameter_active=("tested_parameter_active", "sum")).to_dict("index")
    allcls = {m: pd.Series([a["cls"] for r in res.values() if r["model"] == m for a in r["active"]]).value_counts().to_dict() for m in ("3PL", "4PL")}
    allpar = {m: pd.Series([f"{a['param']}={a['bound']:g}" for r in res.values() if r["model"] == m for a in r["active"]]).value_counts().to_dict() for m in ("3PL", "4PL")}
    s = dict(by_model=summ, coordinate_classes=allcls, coordinate_bounds=allpar, max_kkt={m: max(r["kkt"] for r in res.values() if r["model"] == m) for m in ("3PL", "4PL")})
    (out / "phase_a_summary.json").write_text(json.dumps(s, indent=1, default=int)); print(json.dumps(s, indent=1, default=int))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
