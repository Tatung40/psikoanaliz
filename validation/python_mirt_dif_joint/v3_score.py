"""Score V3 cold starts on the archived Python GH201 likelihood. No refit and no limit change."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from validation.python_mirt_dif_joint.recovery import Likelihood, diagnostics


def main(source, cold_path):
    source, cold_path = Path(source), Path(cold_path)
    fits = pd.read_csv(source / "python_fits.csv", keep_default_na=False)
    dif = pd.read_csv(source / "python_dif.csv")
    py = json.loads((source / "python_coefficients.json").read_text())
    cold = json.loads(cold_path.read_text())
    rows = []
    ll_r, ll_py = {}, {}
    for entry in cold:
        k = int(entry["row"])
        row = fits.iloc[k]
        frame = pd.read_csv(source / f"data_{row.Fixture}.csv")
        target = Likelihood(row, py[k], frame, "python", "exact")
        py_ll = target(target.x)[0]
        ll_py[k] = py_ll
        if "error" in entry:
            rows.append(dict(row=k, error=entry["error"], seconds=entry.get("seconds")))
            continue
        fun = Likelihood(row, entry["coefficients"], frame, "r", "exact")
        native = Likelihood(row, entry["coefficients"], frame, "r", "r")
        try:
            exact = diagnostics(fun, fun.x, curvature=True)
            curvature_error = None
        except np.linalg.LinAlgError as exc:
            exact = diagnostics(fun, fun.x, curvature=False)
            exact.update(information_min=None, condition=None, curvature_stability=None, regular=False)
            curvature_error = type(exc).__name__
        own = diagnostics(native, native.x, curvature=False)
        active = [a["parameter"] for a in exact["active"]]
        lat = 0.0
        for i, key in enumerate(target.keys):
            if key[0] not in ("mu", "sd"):
                continue
            j = fun.keys.index(key)
            lat = max(lat, abs(target.x[i] - fun.x[j]) if key[0] == "mu" else abs(target.x[i] ** 2 - fun.x[j] ** 2))
        rows.append(dict(
            row=k, converged=bool(entry["converged"]), iterations=entry["iterations"], seconds=entry["seconds"],
            delta_loglik=exact["loglik"] - py_ll, delta_latent=lat,
            kkt_gh201=exact["kkt_per_person"], kkt_native=own["kkt_per_person"],
            feasible=bool(exact["feasible"] and own["feasible"]), information_min=exact.get("information_min"),
            condition=exact.get("condition"), curvature_stability=exact.get("curvature_stability"),
            curvature_error=curvature_error,
            regular=exact.get("regular"), n_active=len(active), boundary=bool(active),
            violations=len(exact["violations"]) + len(own["violations"])))
        ll_r[k] = exact["loglik"]
    contrasts = []
    model = fits.iloc[int(cold[0]["row"])].Model
    sub = dif[dif.Model == model]
    for t in sub.itertuples():
        h1 = fits.index[(fits.Model == model) & (fits.Groups == t.Groups) & np.isclose(fits.LogLik, t.LogLik_H1)][0]
        h0 = fits.index[(fits.Model == model) & (fits.Groups == t.Groups) & np.isclose(fits.LogLik, t.LogLik_H0)][0]
        if h1 not in ll_r or h0 not in ll_r:
            contrasts.append(dict(item=t.Item, groups=t.Groups, family=t.Family, missing=True))
            continue
        lr_r = 2 * (ll_r[h1] - ll_r[h0]); lr_py = 2 * (ll_py[h1] - ll_py[h0])
        bound = rows[next(i for i, r in enumerate(rows) if r["row"] == h1)].get("boundary") or rows[next(i for i, r in enumerate(rows) if r["row"] == h0)].get("boundary")
        contrasts.append(dict(item=t.Item, groups=t.Groups, family=t.Family, delta_lr=abs(lr_r - lr_py), boundary=bool(bound)))
    ok = [r for r in rows if "delta_loglik" in r]
    summary = dict(
        model=model, n=len(rows), errors=sum("error" in r for r in rows),
        max_abs_loglik=max((abs(r["delta_loglik"]) for r in ok), default=None),
        max_abs_latent=max((r["delta_latent"] for r in ok), default=None),
        max_kkt_gh201=max((r["kkt_gh201"] for r in ok), default=None),
        max_kkt_native=max((r["kkt_native"] for r in ok), default=None),
        min_information=min((r["information_min"] if r["information_min"] is not None else -np.inf for r in ok), default=None),
        max_condition=max((r["condition"] if r["condition"] is not None and np.isfinite(r["condition"]) else np.inf for r in ok), default=None),
        max_curvature_stability=max((r["curvature_stability"] if r["curvature_stability"] is not None and np.isfinite(r["curvature_stability"]) else np.inf for r in ok), default=None),
        max_abs_lr=max((c["delta_lr"] for c in contrasts if "delta_lr" in c), default=None),
        cpu_seconds=sum(r.get("seconds") or 0 for r in rows),
        any_boundary=any(r.get("boundary") for r in rows),
        inference=False)
    passed = (summary["errors"] == 0 and ok and all(r["feasible"] and r["violations"] == 0 for r in ok)
              and summary["max_abs_loglik"] <= 0.001 and summary["max_abs_latent"] <= 0.005
              and summary["max_abs_lr"] <= 0.001
              and summary["max_kkt_gh201"] <= 1e-5 and summary["max_kkt_native"] <= 1e-5
              and summary["min_information"] > 0 and summary["max_condition"] <= 1e8
              and summary["max_curvature_stability"] <= 0.001)
    summary["numerical"] = bool(passed)
    summary["status"] = "NUMERICALLY RECOVERED / INFERENCE WITHHELD" if passed else "UNRECOVERED / INFERENCE WITHHELD"
    out = cold_path.with_name(cold_path.stem + "_scored.json")
    out.write_text(json.dumps(dict(summary=summary, rows=rows, contrasts=contrasts), indent=1))
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
