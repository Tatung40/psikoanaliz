"""RECOVERY_PROTOCOL_V5: 4PL rows 80, 77, 93, 102. Stages: gate, reference (cold Python reference), recovery (R grid + polish)."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from validation.python_mirt_dif_joint.v4 import SRC, V3E, rfit, to_r

HERE = Path(__file__).parent
PF = HERE / "RECOVERY_PROTOCOL_V5.json"; V5 = json.loads(PF.read_text()); L = V5["limits"]
REF = Path("validation/evidence/recovery_v5/reference")


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a): return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()


def frozen(path):
    """File added in exactly one commit, unchanged since, and that commit is an ancestor of HEAD."""
    commits = git("log", "--format=%H", "--", str(path)).split()
    return len(commits) == 1 and not subprocess.run(["git", "merge-base", "--is-ancestor", commits[0], "HEAD"]).returncode \
        and not git("status", "--porcelain", "--", str(path)), commits


def gate(stage):
    import numpy, scipy, mirt, pandas
    env = V5["environment"]; bad = []
    got = (sys.version.split()[0], numpy.__version__, scipy.__version__, mirt.__version__, pandas.__version__)
    if got != (env["python"], env["numpy"], env["scipy"], env["python_mirt"], env["pandas"]): bad.append(f"python env {got}")
    r = git("rev-parse", "HEAD")
    rv = subprocess.run(["Rscript", "-e", 'cat(as.character(getRversion()), as.character(packageVersion("mirt")), as.character(packageVersion("nloptr")))'],
                        capture_output=True, text=True).stdout.split()
    if rv != [env["R"], env["R_mirt"], env["R_nloptr"]]: bad.append(f"R env {rv}")
    ok, c = frozen(PF)
    if not ok: bad.append(f"protocol not frozen in one ancestor commit {c}")
    bad += [f"source hash {p}" for p, h in V5["source_sha256"].items() if sha(p) != h]
    m = json.loads((HERE / "BASELINE_MANIFEST.json").read_text())
    bad += [f"baseline {f}" for f, h in m["files"].items() if sha(SRC / f) != h]
    if stage == "recovery":
        ok, c = frozen(REF / "REFERENCE_MANIFEST.json")
        if not ok: bad.append(f"reference manifest not frozen {c}")
        else:
            man = json.loads((REF / "REFERENCE_MANIFEST.json").read_text())
            bad += [f"reference hash {f}" for f, h in man["files"].items() if sha(REF / f) != h]
            if man["protocol_sha256"] != sha(PF): bad.append("reference built under another protocol")
    print(json.dumps(dict(stage=stage, head=r, python=got, R=rv, failures=bad), indent=1))
    if bad: sys.exit("GATE FAILED: " + "; ".join(bad))


def diag_all(row, coef, engine, native):
    from validation.python_mirt_dif_joint.v3_evaluate import lik, diag
    Ln = lik(SRC, row, coef, engine, native); Le = lik(SRC, row, coef, engine, "exact")
    dn = diag(Ln, Ln.x, True); de = diag(Le, Le.x, True)
    return dict(native_loglik=dn["loglik"], exact_loglik=de["loglik"], kkt_native=dn["kkt_per_person"], kkt_common=de["kkt_per_person"],
                feasible=bool(dn["feasible"]), active=len(dn["active"]), lambda_min_native=dn["information_min"], condition_native=dn["condition"],
                stability_native=dn["curvature_stability"], lambda_min_common=de["information_min"], condition_common=de["condition"],
                stability_common=de["curvature_stability"])


def reference(out):
    from validation.python_mirt_dif_joint.v3_python_4pl import fit_row
    out.mkdir(parents=True, exist_ok=True); res = []
    for row in V5["rows"]:
        r = fit_row(SRC, row, 201); r.update(diag_all(row, r["coefficients"], "python", "python201")); res.append(r)
        print(row, r["loglik"], r["native_loglik"], r["kkt_native"], r["kkt_common"], round(r["cpu_seconds"], 1), flush=True)
    (out / "reference.json").write_text(json.dumps(res, default=float))
    import numpy, scipy, mirt, pandas
    man = dict(protocol_sha256=sha(PF), head=git("rev-parse", "HEAD"), versions=dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__,
               python_mirt=mirt.__version__, pandas=pandas.__version__), source_sha256=V5["source_sha256"], files={"reference.json": sha(out / "reference.json")})
    (out / "REFERENCE_MANIFEST.json").write_text(json.dumps(man, indent=1))


def gates_of(e, mapping_ok):
    g = dict(kkt_native_r=e["kkt_native_r"] <= L["kkt_per_person"], kkt_native_python=e["kkt_native_python"] <= L["kkt_per_person"],
             kkt_common_r=e["kkt_common_r"] <= L["kkt_per_person"], kkt_common_python=e["kkt_common_python"] <= L["kkt_per_person"],
             feasible=bool(e["feasible_r"]), d_loglik=abs(e["d_loglik"]) <= L["loglik_abs"], latent=e["latent_abs"] <= L["latent_abs"],
             lambda_min=e["lambda_min_r"] > 0, condition=e["condition_r"] <= L["condition_max"], stability=e["stability_r"] <= L["curvature_stability_max"],
             lambda_min_common=e["lambda_min_common_r"] > 0 and e["lambda_min_common_python"] > 0,
             condition_common=e["condition_common_r"] <= L["condition_max"] and e["condition_common_python"] <= L["condition_max"], mapping=mapping_ok)
    return {k: bool(v) for k, v in g.items()}


def recovery(out):
    from validation.python_mirt_dif_joint.v3_evaluate import lik, evaluate
    out.mkdir(parents=True, exist_ok=True)
    ref = {r["row"]: r for r in json.loads((REF / "reference.json").read_text())}
    grid = V5["r_start_grid"]; ids = [g["id"] for g in grid]; rows_out = []
    for row in V5["rows"]:
        starts = []
        for st in grid:
            rec = rfit(dict(row=row, mode="fit", quadpts=201, start=st), out / f"{row}_{st['id']}.json")
            if "error" in rec: starts.append(dict(start=st["id"], error=rec["error"], r_seconds=rec.get("seconds"))); continue
            Lr = lik(SRC, row, rec["coefficients"], "r", "r201"); ll_em = float(Lr(Lr.x)[0]); t = time.process_time()
            res = minimize(lambda v: tuple(-w for w in Lr(v)), Lr.x, jac=True, method="L-BFGS-B", bounds=Lr.bounds,
                           options=dict(ftol=1e-15, gtol=1e-12, maxiter=10000, maxfun=100000))
            ll_pol = float(Lr(res.x)[0]); use = ll_pol >= ll_em - 1e-9; x = res.x if use else Lr.x
            coef = to_r(Lr.coefficients(x), "4PL")
            ev = rfit(dict(row=row, mode="eval", quadpts=201, values=coef), out / f"{row}_{st['id']}_eval.json")
            starts.append(dict(start=st["id"], start_feasible=rec["start_feasible"], r_em_loglik=rec["loglik"], r_em_iterations=rec["iterations"],
                               r_em_converged=rec["converged"], r_seconds=rec["seconds"], em_mapping=abs(ll_em - rec["loglik"]),
                               em_coefficients=to_r(Lr.coefficients(Lr.x), "4PL"), polished_loglik=ll_pol, polish_used=bool(use),
                               polish_message=str(res.message), polish_iterations=int(res.nit), polish_cpu=time.process_time() - t,
                               native_loglik=float(Lr(x)[0]), r_eval_loglik=ev.get("loglik"), r_eval_error=ev.get("error"),
                               r_eval_mapping=abs(ev["loglik"] - float(Lr(x)[0])) if "loglik" in ev else None, coefficients=coef))
            s = starts[-1]; print(row, s["start"], s["r_em_loglik"], s["native_loglik"], s["polish_used"], s["r_eval_mapping"], round(s["r_seconds"], 1), round(s["polish_cpu"], 1), flush=True)
        ok = [s for s in starts if "error" not in s]
        rec = dict(row=row, reference=dict((k, ref[row][k]) for k in ref[row] if k != "coefficients"), starts=starts)
        if ok:
            best = sorted(ok, key=lambda s: (-round(s["native_loglik"], 9), ids.index(s["start"])))[0]; rec["selected"] = best["start"]
            F, _, _ = evaluate(SRC, [dict(row=row, coefficients=best["coefficients"], converged=True, iterations=-1, seconds=0.)], "4PL",
                               py_coefs={str(row): ref[row]["coefficients"]}, py_scheme="python201", r_scheme="r201")
            e = {k: (v.item() if hasattr(v, "item") else v) for k, v in F[F.row == row].iloc[0].items()}; rec["eval"] = e
            mapping_ok = best["em_mapping"] <= 1e-5 and best["r_eval_mapping"] is not None and best["r_eval_mapping"] <= 1e-5
            rec["gates"] = gates_of(e, mapping_ok); rec["row_pass"] = all(rec["gates"].values())
            rec["failed"] = [k for k, v in rec["gates"].items() if not v]
        else:
            rec.update(selected=None, row_pass=False, failed=["no R candidate"])
        rows_out.append(rec); (out / "rows.json").write_text(json.dumps(rows_out, default=float))
        print(json.dumps(dict(row=row, selected=rec.get("selected"), row_pass=rec["row_pass"], failed=rec["failed"],
                              eval={k: rec.get("eval", {}).get(k) for k in ("kkt_native_r", "kkt_native_python", "kkt_common_r", "kkt_common_python", "d_loglik",
                                                                            "latent_abs", "lambda_min_r", "condition_r", "stability_r", "active_r")}), default=float), flush=True)
        if row == V5["decisive_row"] and not rec["row_pass"]:
            print("DECISIVE ROW FAILED: STOP"); (out / "STOP.json").write_text(json.dumps(dict(row=row, failed=rec["failed"]))); return
    if not all(r["row_pass"] for r in rows_out):
        (out / "summary.json").write_text(json.dumps(dict(rows_pass=[r["row"] for r in rows_out if r["row_pass"]], model="UNRECOVERED", inference="WITHHELD")))
        return
    arch = pd.read_csv(V3E / "4PL/v3_4PL_rows.csv")
    ex_r = dict(zip(arch.row, arch.exact_r)); ex_p = dict(zip(arch.row, arch.exact_python)); act = dict(zip(arch.row, arch.active_r + arch.active_python))
    for r in rows_out:
        e = r["eval"]; ex_r[r["row"]] = e["exact_r"]; ex_p[r["row"]] = e["exact_python"]; act[r["row"]] = e["active_r"] + e["active_python"]
    fits = pd.read_csv(SRC / "python_fits.csv", keep_default_na=False); dif = pd.read_csv(SRC / "python_dif.csv"); dif = dif[dif.Model == "4PL"]
    idx = {round(v, 9): i for i, v in zip(fits.index[fits.Model == "4PL"], fits.LogLik[fits.Model == "4PL"])}
    lr = pd.DataFrame([dict(Contrast=t.Contrast, Groups=t.Groups, Family=t.Family, Item=t.Item, H1=idx[round(t.LogLik_H1, 9)], H0=idx[round(t.LogLik_H0, 9)])
                       for t in dif.itertuples()])
    lr["LR_r"] = [2 * (ex_r[a] - ex_r[b]) for a, b in zip(lr.H1, lr.H0)]; lr["LR_python"] = [2 * (ex_p[a] - ex_p[b]) for a, b in zip(lr.H1, lr.H0)]
    lr["d_LR"] = (lr.LR_r - lr.LR_python).abs(); lr["touches_v5"] = [bool({a, b} & set(V5["rows"])) for a, b in zip(lr.H1, lr.H0)]
    lr["boundary"] = [bool(act[a] + act[b]) for a, b in zip(lr.H1, lr.H0)]; lr.to_csv(out / "lr_rebuilt.csv", index=False)
    d_ll = [abs(ex_r[k] - ex_p[k]) for k in ex_r]
    summ = dict(rows_pass=32 if int(arch.row_pass.astype(bool).sum()) == 28 else None, max_d_loglik=float(max(d_ll)), max_d_LR=float(lr.d_LR.max()),
                boundary_contrasts=int(lr.boundary.sum()), contrasts=len(lr), inference="WITHHELD")
    summ["model"] = "NUMERICALLY RECOVERED" if summ["rows_pass"] == 32 and summ["max_d_LR"] <= L["lr_abs"] and summ["max_d_loglik"] <= L["loglik_abs"] else "UNRECOVERED"
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    st = sys.argv[1]
    gate({"gate": "preflight"}.get(st, st))
    {"gate": lambda o: None, "reference": reference, "recovery": recovery}[st](Path(sys.argv[2]) if len(sys.argv) > 2 else Path("v5_out"))
