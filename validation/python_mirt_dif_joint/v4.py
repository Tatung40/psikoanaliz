"""RECOVERY_PROTOCOL_V4 orchestrator: gate, Phase A (3PL row 56 active set), Phase B (4PL start grid + polish)."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).parent
V4 = json.loads((HERE / "RECOVERY_PROTOCOL_V4.json").read_text()); L = V4["limits"]
SRC = Path("validation/evidence/python_mirt_dif_joint_305/baseline"); V3E = Path("validation/evidence/python_mirt_dif_joint_305/v3")
PREREG = "7a1d47dc"


def gate():
    import numpy, scipy, mirt, pandas
    env = V4["environment"]; got = (sys.version.split()[0], numpy.__version__, scipy.__version__, mirt.__version__, pandas.__version__)
    want = (env["python"], env["numpy"], env["scipy"], env["python_mirt"], env["pandas"])
    bad = []
    if got != want: bad.append(f"python env {got} != {want}")
    for p, h in V4["source_sha256"].items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h: bad.append(f"source hash {p}")
    pre = subprocess.run(["git", "show", f"{PREREG}:validation/python_mirt_dif_joint/RECOVERY_PROTOCOL_V4.json"], capture_output=True).stdout
    if pre != (HERE / "RECOVERY_PROTOCOL_V4.json").read_bytes(): bad.append("protocol differs from preregistration commit")
    if subprocess.run(["git", "merge-base", "--is-ancestor", PREREG, "HEAD"]).returncode: bad.append("preregistration commit is not an ancestor")
    m = json.loads((HERE / "BASELINE_MANIFEST.json").read_text())
    bad += [f"baseline {f}" for f, h in m["files"].items() if hashlib.sha256((SRC / f).read_bytes()).hexdigest() != h]
    r = subprocess.run(["Rscript", "-e", 'cat(as.character(getRversion()), as.character(packageVersion("mirt")), as.character(packageVersion("nloptr")))'], capture_output=True, text=True).stdout.split()
    if r != [env["R"], env["R_mirt"], env["R_nloptr"]]: bad.append(f"R env {r}")
    print(json.dumps(dict(python=got, R=r, failures=bad), indent=1))
    if bad: sys.exit("GATE FAILED: " + "; ".join(bad))


def rfit(job, out):
    job = dict(src=str(SRC), out=str(out), **job); jf = out.with_suffix(".job.json"); jf.write_text(json.dumps(job))
    t = time.process_time(); w = time.time()
    p = subprocess.run(["Rscript", str(HERE / "v4_fit.R"), str(jf)], capture_output=True, text=True)
    if p.returncode: return dict(row=job["row"], error=(p.stderr or p.stdout)[-800:])
    rec = json.loads(out.read_text()); rec["wall_seconds_total"] = time.time() - w; return rec


def to_r(coef, model):
    out = {}
    for g, c in coef.items():
        items = []
        for q in c["items"]:
            a = q["discrimination"][0]; r = dict(a1=a, d=-a * q["difficulty"][0], g=q["guessing"][0])
            if model == "4PL": r["u"] = q["upper"][0]
            items.append(r)
        out[g] = dict(mean=c["mean"], var=c["var"], items=items)
    return out


def phase_a(out):
    from validation.python_mirt_dif_joint.v3_evaluate import lik, evaluate
    out.mkdir(parents=True, exist_ok=True); row = V4["phaseA"]["row"]; fixed = []; passes = []
    for k in range(5):
        rec = rfit(dict(row=row, mode="fit", quadpts=61, fixed_g=fixed), out / f"A_pass{k}.json")
        if "error" in rec: passes.append(rec); break
        Lr = lik(SRC, row, rec["coefficients"], "r", "r"); ll, sc = Lr(Lr.x)
        cand = sorted({Lr.names[key[1]] for i, key in enumerate(Lr.keys) if key[0] == "c" and 0 < Lr.x[i] <= 1e-4 and sc[i] < 0} - set(fixed))
        rec["rule"] = dict(g_small_negative_score=[dict(item=Lr.names[key[1]], g=float(Lr.x[i]), score=float(sc[i])) for i, key in enumerate(Lr.keys)
                                                   if key[0] == "c" and 0 < Lr.x[i] <= 1e-4], added=cand, evaluator_loglik=float(ll))
        passes.append(rec); print("pass", k, "fixed", fixed, "ll", rec["loglik"], "added", cand, flush=True)
        if not cand: break
        fixed = fixed + cand
    (out / "A_passes.json").write_text(json.dumps(passes))
    final = passes[-1]
    if "error" in final: print("PHASE A: R error", final["error"]); return
    F, Q, s = evaluate(SRC, [final], "3PL")
    F = F[F.row == row]; F.to_csv(out / "A_row56.csv", index=False)
    rows = pd.read_csv(V3E / "3PL/v3_3PL_rows.csv"); lr = pd.read_csv(V3E / "3PL/v3_3PL_lr.csv")
    assert int((rows.row_pass & (rows.row != row)).sum()) == 31
    new = rows[rows.row != row].copy(); new = pd.concat([new, F[[c for c in F.columns if c in new.columns]]], ignore_index=True).sort_values("row")
    er = dict(zip(new.row, new.exact_r)); ep = dict(zip(new.row, new.exact_python))
    lr["LR_r"] = [2 * (er[a] - er[b]) for a, b in zip(lr.H1, lr.H0)]; lr["LR_python"] = [2 * (ep[a] - ep[b]) for a, b in zip(lr.H1, lr.H0)]
    lr["d_LR"] = (lr.LR_r - lr.LR_python).abs()
    act = dict(zip(new.row, new.active_r + new.active_python)); lr["boundary"] = [bool(act[a] + act[b]) for a, b in zip(lr.H1, lr.H0)]
    new.to_csv(out / "A_3PL_rows_rebuilt.csv", index=False); lr.to_csv(out / "A_3PL_lr_rebuilt.csv", index=False)
    r56 = F.iloc[0]
    gates = dict(kkt_native_r=bool(r56.kkt_native_r <= L["kkt_per_person"]), kkt_native_python=bool(r56.kkt_native_python <= L["kkt_per_person"]),
                 feasible=bool(r56.feasible_r), d_loglik=bool(abs(r56.d_loglik) <= L["loglik_abs"]), latent=bool(r56.latent_abs <= L["latent_abs"]),
                 lambda_min=bool(r56.lambda_min_r > 0), condition=bool(r56.condition_r <= L["condition_max"]),
                 stability=bool(r56.stability_r <= L["curvature_stability_max"]), d_LR=bool(lr.d_LR.max() <= L["lr_abs"]))
    summ = dict(row=row, fixed_g=final.get("fixed_g"), passes=len(passes), cpu_r_seconds=sum(p.get("seconds", 0) for p in passes),
                **{k: float(r56[k]) for k in ("kkt_native_r", "kkt_native_python", "kkt_common_r", "kkt_common_python", "d_loglik", "latent_abs",
                                              "lambda_min_r", "condition_r", "stability_r", "active_r")},
                max_d_LR_model=float(lr.d_LR.max()), max_d_loglik_model=float(new.d_loglik.abs().max()), gates=gates, row_pass=all(gates.values()),
                model_rows_pass=int((new.row_pass.astype(bool) & (new.row != row)).sum()) + int(all(gates.values())),
                boundary_contrasts=int(lr.boundary.sum()), contrasts=len(lr), inference="WITHHELD")
    summ["model_numerically_recovered"] = bool(summ["model_rows_pass"] == 32 and summ["max_d_LR_model"] <= L["lr_abs"])
    (out / "A_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"gate": lambda o: gate(), "A": phase_a}[sys.argv[1]](Path(sys.argv[2]) if len(sys.argv) > 2 else Path("v4_out"))
