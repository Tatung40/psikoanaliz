"""Protocol v3 RSM: dedicated block fits (design) and independent exact-R comparison (compare)."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from core.python_mirt_dif_rsm import RSMLikelihood, analyze_joint_rsm

V3 = json.loads(Path(__file__).with_name("RECOVERY_PROTOCOL_V3.json").read_text()); L = V3.get("limits") or V3["unchanged_limits"]   # identical numerical limits in both committed v3 texts
LEV = {"R": "reference", "F0": "F0", "F1": "F1"}


def load(src):
    o = pd.read_csv(Path(src) / "data_ordinal.csv"); items = [c for c in o.columns if c != "G3"]
    return o, items


def design(src, out):
    o, items = load(src)
    r = analyze_joint_rsm(o, items=items, group="G3", levels=["R", "F0", "F1"], anchors=items[:6], studied=items[6:], withhold_unverified=False)
    specs = [dict(row=i, scope=list(s), free=list(fr), loglik=f.log_likelihood, parameters=f.n_parameters, kkt=f.kkt_per_person,
                  active=f.active, x=f.x.tolist(), keys=[list(map(str, k)) for k in f.keys]) for i, ((s, fr), f) in enumerate(r["fits"].items())]
    (Path(out) / "rsm_python.json").write_text(json.dumps(specs)); r["tables"]["DIF"].to_csv(Path(out) / "rsm_python_dif.csv", index=False)
    print(r["tables"]["DIF"].to_string())


class Fun:
    def __init__(self, L):
        self.L = L; self.n = L.n
        self.bounds = np.array([[-np.inf if b[0] is None else b[0], np.inf if b[1] is None else b[1]] for b in L.bounds], float)
        self.keys = L.keys
    def __call__(self, x): return self.L(x)
    def feasible(self, x): return bool(np.isfinite(x).all() and (x >= self.bounds[:, 0] - 1e-9).all() and (x <= self.bounds[:, 1] + 1e-9).all())


def likelihood(src, spec, scheme):
    o, items = load(src); y = o[items].to_numpy(int); g = o.G3.map(LEV).to_numpy()
    scope = spec["scope"]; mask = np.isin(g, scope); gg = g[mask]
    if scope[0] != "reference": gg = np.where(gg == scope[0], "reference", gg)
    sc = ["reference"] + scope[1:]
    return RSMLikelihood(y[mask], gg, sc, {items.index(i) for i in spec["free"]}, 4, scheme=scheme), sc


def r_to_x(Lk, sc, rc, spec):
    x = np.zeros(len(Lk.keys)); tol = 0.0
    for kpos, key in enumerate(Lk.keys):
        if key[0] == "b":
            j, grp = key[1], key[2]
            vals = [rc[spec["scope"][sc.index(gname)]]["items"][j] for gname in (sc if grp == "*" else [grp])]
            locs = [q["b1"] - q["c"] for q in vals]; tol = max(tol, max(locs) - min(locs)); x[kpos] = locs[0]
        elif key[0] == "tau":
            q = rc[spec["scope"][0]]["items"][0]; x[kpos] = q[f"b{key[1]}"] - q["b1"]
        elif key[0] in ("mu", "sd"):
            c = rc[spec["scope"][sc.index(key[1])]]; x[kpos] = c["mean"] if key[0] == "mu" else np.sqrt(c["var"])
    for gname in sc:   # common steps identical across all items and groups in the R solution
        for q in rc[spec["scope"][sc.index(gname)]]["items"]:
            ref = rc[spec["scope"][0]]["items"][0]; tol = max(tol, max(abs(q[f"b{v}"] - ref[f"b{v}"]) for v in (1, 2, 3)))
    return x, tol


def compare(src, out):
    from validation.python_mirt_dif_joint.v3_evaluate import diag
    out = Path(out); specs = json.loads((out / "rsm_python.json").read_text()); rr = {r["row"]: r for r in json.loads((out / "r_v3_RSM.json").read_text())}
    rows = []
    for s in specs:
        x = rr.get(s["row"], {"error": "missing"})
        rec = dict(row=s["row"], Groups=" | ".join(s["scope"]), Free=",".join(s["free"]), python_loglik=s["loglik"])
        if "error" in x: rec["error"] = x["error"]; rows.append(rec); continue
        Lp, sc = likelihood(src, s, "python"); Lr, _ = likelihood(src, s, "r"); Le, _ = likelihood(src, s, "exact")
        xp = np.array(s["x"]); xr, ctol = r_to_x(Lr, sc, x["coefficients"], s)
        dn_p = diag(Fun(Lp), xp); dn_r = diag(Fun(Lr), xr, True); de_p = diag(Fun(Le), xp, True); de_r = diag(Fun(Le), xr, True)
        lat = max(abs(xp[i] - xr[i]) if k[0] == "mu" else abs(xp[i] ** 2 - xr[i] ** 2) for i, k in enumerate(Lp.keys) if k[0] in ("mu", "sd"))
        rec.update(r_loglik=x["loglik"], r_mapping_error=abs(Lr(xr)[0] - x["loglik"]), python_mapping_error=abs(Lp(xp)[0] - s["loglik"]),
                   r_constraint_spread=ctol, r_converged=x["converged"], r_iterations=x["iterations"], r_parameters=x["parameters"], python_parameters=s["parameters"],
                   kkt_native_python=dn_p["kkt_per_person"], kkt_native_r=dn_r["kkt_per_person"], kkt_common_python=de_p["kkt_per_person"], kkt_common_r=de_r["kkt_per_person"],
                   feasible_r=dn_r["feasible"], active=len(dn_r["active"]) + len(dn_p["active"]), lambda_min_r=dn_r["information_min"], condition_r=dn_r["condition"],
                   stability_r=dn_r["curvature_stability"], exact_python=de_p["loglik"], exact_r=de_r["loglik"], d_loglik=de_r["loglik"] - de_p["loglik"], latent_abs=float(lat))
        rows.append(rec)
    F = pd.DataFrame(rows); dif = pd.read_csv(out / "rsm_python_dif.csv"); idx = {round(v, 9): i for i, v in zip(F.row, F.python_loglik)}; Fi = F.set_index("row")
    Q = pd.DataFrame([dict(Contrast=t.Contrast, Groups=t.Groups, Item=t.Item, df=t.df, LR_python=2 * (Fi.exact_python[idx[round(t.LogLik_H1, 9)]] - Fi.exact_python[idx[round(t.LogLik_H0, 9)]]),
                           LR_r=2 * (Fi.exact_r[idx[round(t.LogLik_H1, 9)]] - Fi.exact_r[idx[round(t.LogLik_H0, 9)]]),
                           df_r=Fi.r_parameters[idx[round(t.LogLik_H1, 9)]] - Fi.r_parameters[idx[round(t.LogLik_H0, 9)]]) for t in dif.itertuples()])
    Q["d_LR"] = (Q.LR_r - Q.LR_python).abs()
    ok = F.get("error", pd.Series([np.nan] * len(F))).isna()
    F["row_pass"] = ok & (F.r_mapping_error <= 1e-5) & (F.r_constraint_spread <= 1e-8) & (F.r_parameters == F.python_parameters) & (F.kkt_native_r <= L["kkt_per_person"]) \
        & (F.kkt_native_python <= L["kkt_per_person"]) & F.feasible_r.fillna(False).astype(bool) & (F.d_loglik.abs() <= L["loglik_abs"]) & (F.latent_abs <= L["latent_abs"])
    s = dict(model="RSM", rows=len(F), rows_pass=int(F.row_pass.sum()), max_d_loglik=float(F.d_loglik.abs().max()), max_d_LR=float(Q.d_LR.max()),
             df_match=bool((Q.df == Q.df_r).all()), max_kkt_native_r=float(F.kkt_native_r.max()), max_kkt_native_python=float(F.kkt_native_python.max()),
             max_kkt_common_r=float(F.kkt_common_r.max()), max_kkt_common_python=float(F.kkt_common_python.max()), min_lambda_r=float(F.lambda_min_r.min()),
             max_condition_r=float(F.condition_r.max()), max_stability_r=float(F.stability_r.max()), max_latent=float(F.latent_abs.max()),
             max_r_mapping=float(F.r_mapping_error.max()), max_constraint_spread=float(F.r_constraint_spread.max()), active_bounds=int(F.active.sum()))
    s["numerically_recovered"] = bool(s["rows_pass"] == s["rows"] and s["max_d_LR"] <= L["lr_abs"] and s["df_match"])
    F.to_csv(out / "v3_RSM_rows.csv", index=False); Q.to_csv(out / "v3_RSM_lr.csv", index=False); (out / "v3_RSM_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1)); print(F.to_csv(index=False))


if __name__ == "__main__":
    {"design": design, "compare": compare}[sys.argv[1]](sys.argv[2], sys.argv[3])
