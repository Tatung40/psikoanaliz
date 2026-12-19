"""Protocol v3 evaluator: every archived row, physical KKT, curvature and GH201 common gates (limits unchanged)."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from validation.python_mirt_dif_joint import recovery as R
from validation.python_mirt_dif_joint.common import nodes as _nodes

V3 = json.loads(Path(__file__).with_name("RECOVERY_PROTOCOL_V3.json").read_text()); L = V3.get("limits") or V3["unchanged_limits"]   # identical numerical limits in both committed v3 texts


def nodes(scheme, mean, var):
    """Adds the v3 201-node native objectives; GH61/61-equispaced/exact GH201 unchanged."""
    if scheme == "python201":
        sd = np.sqrt(var); z, w = np.polynomial.hermite_e.hermegauss(201)
        lw = np.log(w) + (-0.5 * ((z - mean) / sd) ** 2 - np.log(sd)) + 0.5 * z ** 2
        return z, lw - np.logaddexp.reduce(lw), z
    if scheme == "r201":
        th = np.linspace(-6, 6, 201); lw = -0.5 * (th - mean) ** 2 / var
        return th, lw - np.logaddexp.reduce(lw), None
    return _nodes(scheme, mean, var)


R.nodes = nodes


def diag(fun, x, curvature=False):
    """recovery.diagnostics for score/KKT; curvature on the inactive tangent by central differences of the analytic
    score at relative steps 1e-4 and 5e-5, each capped at half the distance to the nearest bound so that every
    evaluation is feasible. Nonfinite results are recorded, never imputed."""
    out = R.diagnostics(fun, x, False)
    if not curvature: return out
    lo, hi = fun.bounds[:, 0], fun.bounds[:, 1]
    inactive = np.flatnonzero((abs(x - lo) > 1e-6) & (abs(hi - x) > 1e-6)); mats = []
    try:
        for step in (1e-4, 5e-5):
            H = np.zeros((len(inactive), len(inactive)))
            for col, i in enumerate(inactive):
                h = min(step * max(1., abs(x[i])), 0.5 * (x[i] - lo[i]), 0.5 * (hi[i] - x[i]))
                a = x.copy(); b = x.copy(); a[i] += h; b[i] -= h
                H[:, col] = -(fun(a)[1][inactive] - fun(b)[1][inactive]) / (2 * h)
            mats.append((H + H.T) / 2)
        H1, H2 = mats; ev = np.linalg.eigvalsh(H2)
        sc = np.sqrt(np.maximum(abs(np.diag(H2)), np.finfo(float).tiny))
        out.update(information_min=float(ev[0]), information_max=float(ev[-1]), condition=float(ev[-1] / ev[0]) if ev[0] > 0 else np.inf,
                   curvature_stability=float(np.max(abs(H1 - H2) / np.outer(sc, sc))))
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        out.update(information_min=np.nan, condition=np.nan, curvature_stability=np.nan)
    return out


def lik(src, row, coef, engine, scheme):
    fits = pd.read_csv(src / "python_fits.csv", keep_default_na=False)
    r = fits.iloc[row]; frame = pd.read_csv(src / f"data_{r.Fixture}.csv")
    if engine == "python": coef = {(r.Groups.split(" | ")[0] if g == "reference" else g): v for g, v in coef.items()}
    return R.Likelihood(r, coef, frame, engine=engine, scheme=scheme)


def evaluate(src, rv3, model, py_coefs=None, py_scheme="python", r_scheme="r"):
    src = Path(src); fits = pd.read_csv(src / "python_fits.csv", keep_default_na=False)
    base = json.loads((src / "python_coefficients.json").read_text()) if py_coefs is None else py_coefs
    rows, recs = [], {x["row"]: x for x in rv3}
    for k in fits.index[fits.Model == model]:
        x = recs.get(int(k))
        out = dict(row=int(k), Groups=fits.Groups[k], Free_slopes=fits.Free_slopes[k], Free_intercepts=fits.Free_intercepts[k])
        pyc = (base[k] if k < len(base) else None) if isinstance(base, list) else base.get(str(k))
        if x is None or "error" in x or pyc is None:
            out.update(error=(x or {}).get("error", "missing R or Python fit")); rows.append(out); continue
        fp = lik(src, k, pyc, "python", py_scheme)
        fr = lik(src, k, x["coefficients"], "r", r_scheme)
        ep = lik(src, k, pyc, "python", "exact")
        er = lik(src, k, x["coefficients"], "r", "exact")
        dn_p = diag(fp, fp.x); dn_r = diag(fr, fr.x, True)
        de_p = diag(ep, ep.x, True); de_r = diag(er, er.x, True)
        lat = max(abs(fp.x[i] - fr.x[fr.keys.index(key)]) if key[0] == "mu" else abs(fp.x[i] ** 2 - fr.x[fr.keys.index(key)] ** 2)
                  for i, key in enumerate(fp.keys) if key[0] in ("mu", "sd"))
        out.update(r_converged=x["converged"], r_iterations=x["iterations"], r_seconds=x["seconds"], r_start_feasible=x.get("start_feasible"),
                   kkt_native_python=dn_p["kkt_per_person"], kkt_native_r=dn_r["kkt_per_person"],
                   kkt_common_python=de_p["kkt_per_person"], kkt_common_r=de_r["kkt_per_person"],
                   feasible_r=dn_r["feasible"], active_r=len(dn_r["active"]), active_python=len(dn_p["active"]),
                   lambda_min_r=dn_r.get("information_min"), condition_r=dn_r.get("condition"), stability_r=dn_r.get("curvature_stability"),
                   lambda_min_common_r=de_r.get("information_min"), condition_common_r=de_r.get("condition"),
                   lambda_min_common_python=de_p.get("information_min"), condition_common_python=de_p.get("condition"),
                   exact_python=de_p["loglik"], exact_r=de_r["loglik"], d_loglik=de_r["loglik"] - de_p["loglik"], latent_abs=float(lat))
        rows.append(out)
    F = pd.DataFrame(rows)
    dif = pd.read_csv(src / "python_dif.csv"); dif = dif[dif.Model == model]
    idx = {round(v, 9): i for i, v in zip(fits.index[fits.Model == model], fits.LogLik[fits.Model == model])}
    lr = []
    for t in dif.itertuples():
        h1, h0 = idx[round(t.LogLik_H1, 9)], idx[round(t.LogLik_H0, 9)]
        a, b = F.set_index("row").loc[h1], F.set_index("row").loc[h0]
        ok = "error" not in F or (pd.isna(a.get("error")) and pd.isna(b.get("error")))
        lr.append(dict(Contrast=t.Contrast, Groups=t.Groups, Family=t.Family, Item=t.Item, df=t.df, H1=h1, H0=h0,
                       LR_python=2 * (a.exact_python - b.exact_python) if ok else np.nan, LR_r=2 * (a.exact_r - b.exact_r) if ok else np.nan,
                       boundary=bool(ok and (a.active_r + b.active_r + a.active_python + b.active_python) > 0)))
    Q = pd.DataFrame(lr); Q["d_LR"] = (Q.LR_r - Q.LR_python).abs()
    good = F.get("error", pd.Series([np.nan] * len(F))).isna()
    row_pass = good & (F.kkt_native_r <= L["kkt_per_person"]) & (F.kkt_native_python <= L["kkt_per_person"]) & F.feasible_r.fillna(False).astype(bool) \
        & (F.d_loglik.abs() <= L["loglik_abs"]) & (F.latent_abs <= L["latent_abs"])
    F["row_pass"] = row_pass
    summ = dict(model=model, rows=len(F), rows_pass=int(row_pass.sum()), errors=int((~good).sum()),
                max_d_loglik=float(F.d_loglik.abs().max()), max_d_LR=float(Q.d_LR.max()),
                max_kkt_native_r=float(F.kkt_native_r.max()), max_kkt_native_python=float(F.kkt_native_python.max()),
                max_kkt_common_r=float(F.kkt_common_r.max()), max_kkt_common_python=float(F.kkt_common_python.max()),
                min_lambda_r=float(F.lambda_min_r.min()), max_condition_r=float(F.condition_r.max()), max_stability_r=float(F.stability_r.max()),
                max_latent=float(F.latent_abs.max()), boundary_contrasts=int(Q.boundary.sum()), contrasts=len(Q),
                r_seconds=float(F.r_seconds.sum()), r_unconverged=int((F.r_converged == False).sum()))
    summ["numerically_recovered"] = bool(summ["rows_pass"] == summ["rows"] and summ["max_d_LR"] <= L["lr_abs"])
    summ["inference"] = "WITHHELD (boundary-active contrasts)" if summ["boundary_contrasts"] else "WITHHELD (not certified)"
    return F, Q, summ


if __name__ == "__main__":
    src, rfile, model, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    F, Q, s = evaluate(src, json.loads(rfile.read_text()), model)
    F.to_csv(out / f"v3_{model}_rows.csv", index=False); Q.to_csv(out / f"v3_{model}_lr.csv", index=False)
    (out / f"v3_{model}_summary.json").write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1))
