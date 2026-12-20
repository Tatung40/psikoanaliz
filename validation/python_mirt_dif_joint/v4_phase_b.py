"""RECOVERY_PROTOCOL_V4 Phase B: 4PL rows 77/80/93/102, preregistered cold-start grid, EM + active-set polish of the R native objective."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from validation.python_mirt_dif_joint.v4 import V4, L, SRC, V3E, rfit, to_r


def phase_b(out):
    from validation.python_mirt_dif_joint.v3_evaluate import lik, evaluate, diag
    from validation.python_mirt_dif_joint.v3_python_4pl import fit_row
    out.mkdir(parents=True, exist_ok=True); arch = pd.read_csv(V3E / "4PL/v3_4PL_rows.csv").set_index("row"); results = []
    for row in V4["phaseB"]["rows"]:
        py = fit_row(SRC, row, 201); Lpe = lik(SRC, row, py["coefficients"], "python", "exact")
        repro = abs(Lpe(Lpe.x)[0] - arch.exact_python[row])
        if repro > 1e-9: sys.exit(f"STOP: Python 4PL row {row} does not reproduce archived exact_python ({repro})")
        starts = []
        for st in V4["phaseB"]["r_start_grid"]:
            rec = rfit(dict(row=row, mode="fit", quadpts=201, start=st), out / f"B_{row}_{st['id']}.json")
            if "error" in rec: starts.append(dict(start=st["id"], error=rec["error"])); continue
            Lr = lik(SRC, row, rec["coefficients"], "r", "r201"); ll_em = float(Lr(Lr.x)[0])
            t = time.process_time()
            res = minimize(lambda v: tuple(-w for w in Lr(v)), Lr.x, jac=True, method="L-BFGS-B", bounds=Lr.bounds,
                           options=dict(ftol=1e-15, gtol=1e-12, maxiter=10000, maxfun=100000))
            ll_pol = float(Lr(res.x)[0]); use = ll_pol >= ll_em - 1e-9; x = res.x if use else Lr.x
            coef_r = to_r(Lr.coefficients(x), "4PL")
            ev = rfit(dict(row=row, mode="eval", quadpts=201, values=coef_r), out / f"B_{row}_{st['id']}_eval.json")
            starts.append(dict(start=st["id"], r_em_loglik=rec["loglik"], evaluator_em_loglik=ll_em, em_mapping=abs(ll_em - rec["loglik"]),
                               polished_loglik=ll_pol, polish_used=bool(use), polish_message=str(res.message), polish_cpu=time.process_time() - t,
                               r_iterations=rec["iterations"], r_seconds=rec["seconds"], start_feasible=rec["start_feasible"],
                               r_eval_loglik=ev.get("loglik"), r_eval_mapping=abs(ev["loglik"] - float(Lr(x)[0])) if "loglik" in ev else None,
                               coefficients=coef_r, native_loglik=float(Lr(x)[0])))
        ok = [s for s in starts if "error" not in s]
        best = sorted(ok, key=lambda s: (-round(s["native_loglik"], 9), [g["id"] for g in V4["phaseB"]["r_start_grid"]].index(s["start"])))[0] if ok else None
        rec = dict(row=row, python=dict(loglik=py["loglik"], iterations=py["iterations"], cpu=py["cpu_seconds"], converged=py["converged"], reproduction=repro),
                   starts=starts, selected=best["start"] if best else None)
        if best:
            F, Q, s = evaluate(SRC, [dict(row=row, coefficients=best["coefficients"], converged=True, iterations=-1, seconds=0.)], "4PL",
                               py_coefs={str(row): py["coefficients"]}, py_scheme="python201", r_scheme="r201")
            F = F[F.row == row].iloc[0]; rec["eval"] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer, bool, np.bool_)) else str(v)) for k, v in F.items()}
            rec["mapping_ok"] = bool(best["r_eval_mapping"] is not None and best["r_eval_mapping"] <= 1e-5 and best["em_mapping"] <= 1e-5)
        results.append(rec); print(json.dumps({k: v for k, v in rec.items() if k != "starts"}, default=str)[:1500], flush=True)
        for s in starts: print(row, s.get("start"), s.get("native_loglik"), s.get("error", "")[:200], flush=True)
    (out / "B_results.json").write_text(json.dumps(results, default=float))
    arch_lr = pd.read_csv(V3E / "4PL/v3_4PL_rows.csv")
    ex_r = dict(zip(arch_lr.row, arch_lr.exact_r)); ex_p = dict(zip(arch_lr.row, arch_lr.exact_python)); act = dict(zip(arch_lr.row, arch_lr.active_r + arch_lr.active_python))
    rowsum = []
    for r in results:
        e = r.get("eval")
        if not e: rowsum.append(dict(row=r["row"], row_pass=False, reason="no R candidate")); continue
        ex_r[r["row"]] = e["exact_r"]; ex_p[r["row"]] = e["exact_python"]; act[r["row"]] = e["active_r"] + e["active_python"]
        g = dict(kkt_native_r=e["kkt_native_r"] <= L["kkt_per_person"], kkt_native_python=e["kkt_native_python"] <= L["kkt_per_person"],
                 kkt_common_r=e["kkt_common_r"] <= L["kkt_per_person"], kkt_common_python=e["kkt_common_python"] <= L["kkt_per_person"],
                 feasible=e["feasible_r"] in ("True", 1.0, True), d_loglik=abs(e["d_loglik"]) <= L["loglik_abs"], latent=e["latent_abs"] <= L["latent_abs"],
                 lambda_min=e["lambda_min_r"] > 0, condition=e["condition_r"] <= L["condition_max"], stability=e["stability_r"] <= L["curvature_stability_max"],
                 mapping=r["mapping_ok"])
        rowsum.append(dict(row=r["row"], selected=r["selected"], row_pass=all(bool(v) for v in g.values()), failed=[k for k, v in g.items() if not v],
                           **{k: e[k] for k in ("kkt_native_r", "kkt_native_python", "kkt_common_r", "kkt_common_python", "d_loglik", "latent_abs",
                                                "lambda_min_r", "condition_r", "stability_r", "active_r")}))
    # contrasts touching the four rows, from the archived python_dif mapping (V3 evaluator convention)
    fits = pd.read_csv(SRC / "python_fits.csv", keep_default_na=False); dif = pd.read_csv(SRC / "python_dif.csv"); dif = dif[dif.Model == "4PL"]
    idx = {round(v, 9): i for i, v in zip(fits.index[fits.Model == "4PL"], fits.LogLik[fits.Model == "4PL"])}
    lr = []
    for t in dif.itertuples():
        h1, h0 = idx[round(t.LogLik_H1, 9)], idx[round(t.LogLik_H0, 9)]
        lr.append(dict(Contrast=t.Contrast, Groups=t.Groups, Family=t.Family, Item=t.Item, H1=h1, H0=h0, touches=bool({h1, h0} & set(V4["phaseB"]["rows"])),
                       d_LR=abs(2 * (ex_r[h1] - ex_r[h0]) - 2 * (ex_p[h1] - ex_p[h0])), boundary=bool(act[h1] + act[h0])))
    lr = pd.DataFrame(lr); lr.to_csv(out / "B_4PL_lr_rebuilt.csv", index=False)
    arch_pass = int(arch_lr.row_pass.astype(bool).sum())
    summ = dict(rows=rowsum, max_d_LR_touching=float(lr.loc[lr.touches, "d_LR"].max()), max_d_LR_model=float(lr.d_LR.max()),
                model_rows_pass=arch_pass + sum(r["row_pass"] for r in rowsum), boundary_contrasts=int(lr.boundary.sum()), contrasts=len(lr), inference="WITHHELD")
    summ["model_numerically_recovered"] = bool(summ["model_rows_pass"] == 32 and summ["max_d_LR_model"] <= L["lr_abs"])
    (out / "B_summary.json").write_text(json.dumps(summ, indent=1, default=float)); print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    phase_b(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("v4_out"))
