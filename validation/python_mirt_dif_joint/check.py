"""Compare archived Python joint-DIF fits with the independent R mirt refits under PROTOCOL limits."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

d = Path(sys.argv[1] if len(sys.argv) > 1 else "joint_out")
L = json.loads((Path(__file__).parent / "PROTOCOL.json").read_text())["limits"]
py, r = pd.read_csv(d / "python_fits.csv", keep_default_na=False), pd.read_csv(d / "r_fits.csv")
assert len(py) == len(r) and (r.row.to_numpy() == np.arange(len(py))).all()
rows = []
def add(kind, key, a, b, limit):
    err = abs(float(a) - float(b)); rows.append(dict(kind=kind, key=key, python=a, r=b, abs_error=err, limit=limit, ok=bool(err <= limit)))
for k in range(len(py)):
    p, q = py.iloc[k], r.iloc[k]; key = f"{p.Model}|{p.Groups}|S:{p.Free_slopes}|I:{p.Free_intercepts}"
    rows.append(dict(kind="converged", key=key, python=p.Converged, r=q.Converged, abs_error=np.nan, limit=np.nan,
                     ok=str(p.Converged) == "True" and bool(q.Converged)))
    add("parameters", key, p.Parameters, q.Parameters, L["df_and_parameters"])
    add("loglik", key, p.LogLik, q.LogLik, L["loglik_abs"])
    scope = p.Groups.split(" | ")
    pl = {(scope[0] if x["Group"] == "reference" else x["Group"]): x for x in json.loads(p.Latent)}
    for x in json.loads(q.Latent):
        for m in ("Mean", "Variance"): add("latent_" + m.lower(), key + "|" + x["Group"], pl[x["Group"]][m], x[m], L["latent_abs"])
# LR and p from each engine's own fits; Holm applied identically to each engine's own p values.
from scipy.stats import chi2
from core.python_mirt_dif import holm
dif = pd.read_csv(d / "python_dif.csv")
index = {(m, g, s, i): q for (m, g, s, i), q in zip(zip(py.Model, py.Groups, py.Free_slopes, py.Free_intercepts), r.LogLik)}
lookup = {(m, g, s, i): ll for m, g, s, i, ll in zip(py.Model, py.Groups, py.Free_slopes, py.Free_intercepts, py.LogLik)}
def ll_r(model, groups, loglik_py):
    hits = [index[k] for k, v in lookup.items() if k[0] == model and k[1] == groups and v == loglik_py]
    assert len(hits) >= 1; return hits[0]
dif["LR_R"] = [2 * (ll_r(m, g, a) - ll_r(m, g, b)) for m, g, a, b in zip(dif.Model, dif.Groups, dif.LogLik_H1, dif.LogLik_H0)]
dif["p_R"] = chi2.sf(dif.LR_R, dif.df)
dif["Holm_R"] = np.nan
for _, i in dif.groupby(["Model", "Contrast", "Family"]).groups.items(): dif.loc[i, "Holm_R"] = holm(dif.loc[i, "p_R"])
hr = pd.read_csv(d / "r_holm.csv")
for t, h in zip(dif.itertuples(), hr.itertuples()):
    key = f"{t.Model}|{t.Contrast}|{t.Groups}|{t.Family}|{t.Item}"
    add("df", key, t.df, t.Params_H1 - t.Params_H0, L["df_and_parameters"])
    add("lr", key, t.LR, t.LR_R, L["lr_abs"])
    add("p", key, t.p_uncertified, t.p_R, L["p_abs"])
    add("holm", key, t.Holm_uncertified, t.Holm_R, L["p_abs"])
    add("holm_algorithm_vs_R_p.adjust", key, t.Holm_uncertified, h.Holm_R_of_python_p, L["holm_algorithm_abs"])
out = pd.DataFrame(rows); out.to_csv(d / "comparison.csv", index=False)
# Diagnostics only (no limit depends on them): which engine reached the higher likelihood.
diag = py[["Model", "Groups", "Free_slopes", "Free_intercepts", "LogLik", "Iterations"]].assign(LogLik_R=r.LogLik, Iter_R=r.Iterations)
diag["R_minus_Python"] = diag.LogLik_R - diag.LogLik
print(diag.groupby("Model").agg(max_abs=("R_minus_Python", lambda v: v.abs().max()), R_higher=("R_minus_Python", lambda v: int((v > 1e-3).sum())),
      Python_higher=("R_minus_Python", lambda v: int((v < -1e-3).sum())), max_iter_py=("Iterations", "max"), max_iter_R=("Iter_R", "max")).to_string())
diag.to_csv(d / "loglik_diagnostics.csv", index=False)
dif.to_csv(d / "lr_comparison.csv", index=False)
bad = out[~out.ok]
summary = out.groupby("kind").agg(n=("ok", "size"), failed=("ok", lambda v: int((~v).sum())), max_abs=("abs_error", "max"))
print(summary.to_string()); print(bad.groupby("kind").key.apply(lambda v: sorted(set(k.split("|")[0] for k in v))).to_string() if len(bad) else "ALL PASS")
(d / "summary.json").write_text(json.dumps(dict(passed=len(bad) == 0, failed=len(bad), checks=len(out),
    failing_models=sorted(set(k.split("|")[0] for k in bad.key))), indent=1))
sys.exit(0 if bad.empty else 1)
