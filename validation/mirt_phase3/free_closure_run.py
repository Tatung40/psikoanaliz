"""Phase 3 free-asymptote closure. Isolated. Reuses fixtures and criteria.
R-native bounds g,u in [0,1] with c<u. Existing tight-bound profiles are not re-run.
"""
import hashlib, json, platform, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy
from validation.mirt_phase3 import engine
from validation.mirt_stage1.compare import likelihood
from validation.r_mirt_phase1.harness import discrepancies

ROOT = Path("validation/mirt_phase3")
CRITERIA = json.loads((ROOT.parent / "mirt_stage1/criteria.json").read_text())
OUT = Path("validation/mirt_phase3/free_closure")
C_BOUNDS = (0.0, 0.999)
U_BOUNDS = (0.001, 1.0)  # Separate boxes do NOT enforce c<u; wide joint-free 4PL is withheld.

def r_run(root, mode):
    target = root / mode
    target.mkdir(exist_ok=True)
    with (target / "stdout.log").open("w") as so, (target / "stderr.log").open("w") as se:
        run = subprocess.run(["Rscript", str(ROOT / "reference.R"), str(root.resolve()), mode],
                             stdout=so, stderr=se)
    if run.returncode:
        raise RuntimeError(f"R {mode} failed {run.returncode}")
    return target

def pack(spec, folder):
    pars = pd.read_csv(folder / "parameters.csv")
    meta = json.loads((folder / "metadata.json").read_text())
    A = pars.filter(regex="^a[1-3]$").to_numpy()
    parts = [A.ravel()[spec.active], pars.delta.to_numpy()]
    if spec.free_c:
        parts.append(pars.c.to_numpy())
    if spec.free_u:
        parts.append(pars.u.to_numpy())
    if spec.correlated:
        parts.append(np.atleast_1d(meta["eta"]))
    return np.concatenate(parts), meta

def run_one(family, q, within, free_c, free_u, name):
    out = OUT / name
    if (out / "report.json").exists():
        return json.loads((out / "report.json").read_text())  # Never refit/overwrite archived cases.
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / f"fixtures/2PL_{q}D.csv")
    J = len(data.columns)
    pattern = np.zeros((J, q), int)
    for d in range(q):
        pattern[d * 4:(d + 1) * 4, d] = 1
    pattern[-2:] = np.ones(q, int) if within else np.eye(q, dtype=int)[0]
    u0 = 0.85 if family == "4PL" else 1.0
    spec = engine.Specification(pattern, family, True, free_c, free_u,
                                c=0.15, u=u0, c_bounds=C_BOUNDS, u_bounds=U_BOUNDS)
    obj = engine.Objective(data, spec, 15)
    start, bounds = spec.start_bounds()
    data.to_csv(out / "data.csv", index=False)
    theta = np.vstack([np.zeros(q), np.eye(q), -np.eye(q),
                       np.linspace(-3, 3, 31)[:, None] * np.ones(q)])
    pd.DataFrame(theta, columns=[f"F{d+1}" for d in range(q)]).to_csv(out / "trace.csv", index=False)
    integ = pd.DataFrame(obj.grid.nodes, columns=[f"F{d+1}" for d in range(q)])
    integ["weight"] = obj.grid.weights
    integ.to_csv(out / "integration.csv", index=False, float_format="%.17g")
    settings = dict(family=family, q=q, within=bool(within), pattern=pattern.tolist(),
                    correlated=True, c=spec.c, u=spec.u, free_c=free_c, free_u=free_u,
                    c_bounds=list(C_BOUNDS), u_bounds=list(U_BOUNDS),
                    Python=platform.python_version(), scipy=scipy.__version__,
                    engine="SciPy fixed-GH15 marginal ML; NOT Python mirt",
                    N=len(data), J=J, n_quadpts=15, seed=20261027,
                    identification="Mean0, unit variances, >=3 positive pure anchors/axis",
                    start=start.tolist(), bounds=[list(b) for b in bounds],
                    criteria_sha256=hashlib.sha256((ROOT.parent/"mirt_stage1/criteria.json").read_bytes()).hexdigest(),
                    data_sha256=hashlib.sha256((out/"data.csv").read_bytes()).hexdigest(),
                    bound_audit="R mirt 1.48 default g,u in [0,1]; c<u required. Tight [0,.5]/[.5,1] not imposed.")
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    result = dict(name=name, status="BLOCKED", settings=settings)
    try:
        print(f"[{name}] preflight", flush=True)
        pre = r_run(out, "preflight")
        pre_x, _ = pack(spec, pre)
        rp0=pd.read_csv(pre/"probabilities.csv").sort_values(["Node","Item"]).Probability.to_numpy().reshape(len(theta),J)
        ri0=pd.read_csv(pre/"information.csv").sort_values(["Node","Item","Row","Column"]).Information.to_numpy().reshape(len(theta),J,q,q)
        pre_checks=dict(probability=discrepancies(engine.probabilities(spec,pre_x,theta),rp0,CRITERIA["mapping_probability"]),
                        information=discrepancies(engine.information(spec,pre_x,theta),ri0,CRITERIA["mapping_information"]),
                        prior=discrepancies(obj.masses(spec.unpack(pre_x)[-1]),pd.read_csv(pre/"prior.csv").weight.to_numpy(),CRITERIA["mapping_prior_mass"]))
        result["preflight"] = pre_checks
        if any(v["status"]!="PASS" for v in pre_checks.values()):raise ValueError("Fixed-parameter mismatch; no calibrations authorized")
        print(f"[{name}] R fit", flush=True)
        fitdir = r_run(out, "fit")
        meta = json.loads((fitdir / "metadata.json").read_text())
        result["R"] = dict(converged=meta.get("converged"), iterations=meta.get("iterations"),
                           logLik=meta.get("logLik"))
        print(f"[{name}] R done conv={meta.get('converged')} it={meta.get('iterations')}", flush=True)
        rx, rmeta = pack(spec, fitdir)
        print(f"[{name}] Python fit", flush=True)
        py = engine.fit(data, spec, n_quadpts=15, max_iter=2000, tol=1e-13)
        result["Python"] = dict(converged=bool(py.get("converged")), iterations=int(py.get("iterations",-1)),
                                logLik=float(py.get("logLik", float("nan"))))
        px = py["parameters"]
        np.save(out/"python_parameters.npy",px)
        (out/"python_fit.json").write_text(json.dumps({k:v for k,v in py.items() if k not in ("objective","specification")},indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+"\n")
        # comparisons
        A_r = rx  # packed
        # use existing discrepancy helper on key quantities
        from validation.mirt_phase3.compare import pack_reference
        # probabilities on trace
        rp = pd.read_csv(fitdir / "probabilities.csv").sort_values(["Node", "Item"]).Probability.to_numpy()
        pp = engine.probabilities(spec, px, theta).ravel()
        result["max_dP"] = float(np.max(np.abs(rp - pp)))
        result["dLL"] = float(abs(float(meta.get("logLik", 0)) - float(py.get("logLik", 0))))
        result["max_dtheta"] = float(np.max(np.abs(rx - px)))
        ok = (result["max_dP"] < CRITERIA["calibration_probability"] and
              result["max_dtheta"] < CRITERIA["calibration_parameters"] and
              result["dLL"] < CRITERIA["common_logLik"] and meta.get("converged") and py.get("converged"))
        result["status"] = "NUMERICALLY VALIDATED / NOT CERTIFIED" if ok else "FAIL"
        print(f"[{name}] dP={result['max_dP']:.3e} dth={result['max_dtheta']:.3e} status={result['status']}", flush=True)
    except Exception as exc:
        result["blocker"] = str(exc)
        print(f"[{name}] ERROR {exc}", flush=True)
    (out / "report.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result

if __name__ == "__main__":
    cases = [
        ("3PL", 2, True, True, False, "free_c_3PL_2D_within"),
        ("3PL", 3, False, True, False, "free_c_3PL_3D_between"),
        ("3PL", 3, True, True, False, "free_c_3PL_3D_within"),
        ("4PL", 2, True, True, True, "free_4PL_2D_within"),
        ("4PL", 3, False, True, True, "free_4PL_3D_between"),
        ("4PL", 3, True, True, True, "free_4PL_3D_within"),
    ]
    sel = sys.argv[1:] or [c[-1] for c in cases]
    summary = []
    for fam, q, within, fc, fu, name in cases:
        if name not in sel:
            continue
        summary.append(run_one(fam, q, within, fc, fu, name))
    complete=[json.loads(p.read_text()) for p in sorted(OUT.glob("*/report.json"))]
    (OUT / "SUMMARY.json").write_text(json.dumps(complete, indent=2, default=str) + "\n")
    print("DONE")
