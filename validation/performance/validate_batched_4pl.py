"""Bounded registered D4 A/B validation; no new simulation study or R fits."""
import hashlib
import importlib.metadata
import inspect
import json
import pathlib
import resource
import sys
import time
import traceback
import urllib.request
from contextlib import nullcontext

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "performance-phase2-output"
OUT.mkdir(exist_ok=True)
resource.setrlimit(resource.RLIMIT_CPU, (600, 610))
from validation.performance.batched_4pl_candidate import candidate, exact

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def sources():
    import mirt.estimation.em as em
    import mirt.estimation._dichotomous_objective as obj
    import mirt.estimation._item_priors as priors
    from scipy.optimize import _lbfgsb_py
    assert importlib.metadata.version("mirt") == "1.2.0"
    assert importlib.metadata.version("scipy") == "1.15.3"
    prototype = ROOT / "validation/performance/4pl_mstep_feasibility_probe.py"
    assert digest(prototype.read_bytes()) == "31765797138a7b9f5d0d8f9e91a9215f1fc41e7fb28258c47d683b29e933b747"
    result = {}
    for module in (em, obj, priors):
        raw = pathlib.Path(inspect.getsourcefile(module)).read_bytes()
        name = module.__name__.replace(".", "/") + ".py"
        pin = "0cf47428e43364d9c1b1c5ac8f2f0c5dc268e3d2"
        expected = urllib.request.urlopen(
            "https://raw.githubusercontent.com/Cameron-Lyons/mirt/" + pin + "/src/" + name,
            timeout=30).read()
        result[name] = {"installed_sha256": digest(raw), "upstream_sha256": digest(expected),
                        "upstream_commit": pin}
        (OUT / pathlib.Path(name).name).write_bytes(raw)
        (OUT / "source_identity.json").write_text(json.dumps(result, indent=2))
        assert raw == expected, "installed mirt source differs from inspected pin: " + name
    (OUT / "scipy_lbfgsb.py").write_text(inspect.getsource(_lbfgsb_py))
    return result

def snapshot(fit):
    import numpy as np
    co = fit.coef()
    V = np.asarray(fit.vcov() if callable(fit.vcov) else fit.vcov)
    assert fit.converged and np.isfinite(V).all() and np.all(np.diag(V) > 0)
    return [co.to_numpy(), V, np.sqrt(np.diag(V)), np.asarray(fit.log_likelihood),
            np.asarray(fit.n_iterations), np.asarray(fit.converged)]

def run():
    import numpy as np
    import pandas as pd
    from core.irt_python_mirt_adapter import fit_python_mirt
    from validation.binary_certification.common import simulate
    result = {"status": "RUNNING", "source_identity": sources(), "cases": [],
              "production_enabled": False, "new_R_fits": 0,
              "limitations": ["D4 conditional point/IRF/information scope only; no new SE/CI certification.",
                             "Archived R evidence is preserved; exact A/B equality transfers existing contracts only.",
                             "Production hook/source amendment deferred until actual equivalence and speed gate passes."]}
    archived = ROOT / "validation/evidence/binary_certification/d4_4pl.json"
    evidence = json.loads(archived.read_text())
    result["archive_sha256"] = digest(archived.read_bytes())
    for seed in (416, 417):
        label = f"sim(N=3000, k=12, seed={seed})"
        row = next(r for r in evidence["fixtures"] if r["fixture"] == label)
        assert row["pass"] and row["python_converged"] and row["kkt"]
        x = simulate("4PL", 3000, 12, seed)  # Reconstruct the registered fixture; no new DGP.
        snapshots = {}
        times = {"baseline": [], "candidate": []}
        checked = False
        for repeat in range(3):
            order = ("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")
            for mode in order:
                with candidate(verify=repeat == 0) if mode == "candidate" else nullcontext():
                    start = time.perf_counter()
                    fit = fit_python_mirt(x, model="4PL", estimation="MAP",
                        n_quadpts=61, max_iter=50000, tol=1e-10).fit
                    elapsed = time.perf_counter() - start
                    snap = snapshot(fit)
                if repeat == 0:
                    snapshots[mode] = snap
                else:
                    times[mode].append(elapsed)
                    for a, b in zip(snapshots.get("baseline", snapshots[mode]), snap):
                        exact(a, b)
            if repeat == 0:
                for a, b in zip(snapshots["baseline"], snapshots["candidate"]):
                    exact(a, b)
                checked = True
        record = {"fixture": label, "all_trajectories_and_outputs_bitwise": checked,
                  "baseline_seconds": times["baseline"], "candidate_seconds": times["candidate"],
                  "paired_speedups": [a / b for a, b in zip(times["baseline"], times["candidate"])],
                  "iterations": int(snapshots["baseline"][4]),
                  "result_sha256": [digest(a.tobytes()) for a in snapshots["baseline"]]}
        result["cases"].append(record)
        (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    result["reproducible_net_speedup"] = all(
        all(b < a for a, b in zip(c["baseline_seconds"], c["candidate_seconds"]))
        for c in result["cases"])
    result["status"] = "PASS" if result["reproducible_net_speedup"] else "NO_NET_BENEFIT"
    result["process_peak_rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["versions"] = {n: importlib.metadata.version(n) for n in ("numpy", "scipy", "mirt", "pandas")}
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    assert result["reproducible_net_speedup"], "candidate withheld: no reproducible paired net benefit"

if __name__ == "__main__":
    try:
        run()
    except BaseException as exc:
        (OUT / "failure.json").write_text(json.dumps({"status": "FAIL", "exception": repr(exc),
            "traceback": traceback.format_exc(), "production_enabled": False}, indent=2))
        traceback.print_exc()
        raise
