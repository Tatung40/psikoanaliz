"""One opt-in positive triangular MGPCM EFA2D R/Python comparison.

Reuses the Phase2 ordinal responses without generating data. This restricted
orthogonal positive-loading parameterization is not arbitrary rotated EFA.
Protocol must be committed before --execute. No retries or fit fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import mirt
import numpy as np
import pandas as pd
from mirt.estimation.quadrature import GaussHermiteQuadrature
from mirt.results.fit_result import FitResult

from core.irt_multidim import fit as production_fit, structure
from core.irt_mirt_scoring import scoring_fit
from validation.mirt_cfa_phase2 import runner as H

ROOT = Path(__file__).resolve().parents[2]
CRITERIA_SHA = "5b666c899ee9cc53e3683b99fe6d192816fdcc0731ca0a32b61607f612910d44"
EXPECTED_PARAMETERS = 89


def prepare(cache, folder, expected_data_sha):
    source = Path(cache) / "GPCM"
    if H.digest(source / "data.csv") != expected_data_sha:
        raise ValueError("Cached ordinal data hash differs from prospective protocol")
    data = pd.read_csv(source / "data.csv")
    if data.shape != (350, 15) or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Registered complete ordinal N350/J15 fixture required")
    if any(set(data[c]) != set(range(5)) for c in data):
        raise ValueError("Every item must have the five observed categories 0..4")
    pattern = np.ones((15, 2), dtype=bool)
    pattern[0, 1] = False
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "data.csv", folder / "data.csv")
    shutil.copyfile(source / "ids.csv", folder / "ids.csv")
    ids = pd.read_csv(folder / "ids.csv").ID
    if len(ids) != 350 or ids.isna().any() or not ids.is_unique:
        raise ValueError("Canonical synthetic IDs/order required")
    raw = data + 1
    raw.to_csv(folder / "raw.csv", index=False)
    cfg = dict(
        name="MGPCM_EFA2D_POSITIVE_TRIANGULAR", model="GPCM", q=2, k=15,
        N=350, n_categories=5, category_labels=[1, 2, 3, 4, 5],
        pattern=pattern.astype(int).tolist(),
        syntax=structure(pattern, correlated=False, exploratory=True),
        correlated=False, covariance_mode="pair", exploratory=True,
        seed=20261202031, dataset="REUSED Phase2 ordinal / NO NEW RESPONSES",
        source_data_sha256=expected_data_sha,
        data_sha256=H.digest(folder / "data.csv"),
        raw_sha256=H.digest(folder / "raw.csv"),
        n_quadpts=15, max_iter=1000, tol=1e-7, priors=None,
        expected_parameters=EXPECTED_PARAMETERS,
        identification="Mean0, fixed covarianceI, first item F2=0, positive free loadings",
        loading_bounds=[.1, 5.], centered_step_bounds=[-6., 6.],
        start="discrimination=1.2*pattern; steps=linspace(-1,1,4)",
        scope="Positive triangular orthogonal 2D only; no rotation/inference claim",
    )
    H.dump(folder / "settings.json", cfg)
    grid = GaussHermiteQuadrature(15, 2)
    pd.DataFrame(np.column_stack((grid.nodes, grid.weights)),
                 columns=["F1", "F2", "weight"]).to_csv(
        folder / "integration.csv", index=False, float_format="%.17g")
    import itertools
    pd.DataFrame(list(itertools.product([-2., -1., 0., 1., 2.], repeat=2)),
                 columns=["F1", "F2"]).to_csv(folder / "trace.csv", index=False)
    return cfg, data, ids.tolist(), pattern


def run_r(folder, mode):
    dest = folder / mode
    if dest.exists():
        raise RuntimeError("Refusing duplicate R execution: " + mode)
    dest.mkdir()
    script = ROOT / "validation/mirt_cfa_phase1/reference.R"
    with (dest / "stdout.log").open("w") as out, (dest / "stderr.log").open("w") as err:
        result = subprocess.run(
            ["Rscript", str(script), str(folder.resolve()), mode],
            stdout=out, stderr=err, timeout=600, check=False,
        )
    H.dump(dest / "execution.json", dict(
        mode=mode, returncode=result.returncode,
        calibration_attempted=(dest / "CALIBRATION_ATTEMPTED").exists()))
    if result.returncode:
        raise RuntimeError("R " + mode + " failed; retained stdout/stderr")


def save_python(folder, result, data, ids, cfg):
    """Retain native calibration and use exact log-space post-fit scoring only."""
    folder.mkdir(exist_ok=True)
    H.dump(folder / "raw_fit.json", result.to_dict(include_standard_errors=False))
    # H.save_native keeps native fit statistics, and fails on a native/common
    # LL mismatch; no native-calibration clipping discrepancy is concealed.
    H.save_native(folder, scoring_fit(result), data, ids, cfg)


def compare_calibration(folder):
    cfg = H.read(folder)
    criteria = json.loads((ROOT / "validation/mirt_stage1/criteria.json").read_text())
    # fixed=True bypasses H's CFA-only free-count formula. Preserve its raw
    # strict mapping result, then apply the registered calibration gates.
    result = H.compare(folder, fixed=True)
    (folder / "fixed_comparison.json").rename(folder / "postfit_mapping_checks.json")
    checks = result["checks"]
    pa = np.load(folder / "Python/arrays.npz")
    rp, ri = H.load_r(folder / "fit", cfg)
    checks["probability"] = H.discrepancy(
        pa["probability"], rp, criteria["calibration_probability"])
    checks["IIF"] = H.discrepancy(
        pa["information"], ri, criteria["calibration_information"])
    fit = FitResult.from_dict(json.loads((folder / "Python/fit.json").read_text()))
    pars = pd.read_csv(folder / "fit/parameters.csv")
    ra = pars[["a1", "a2"]].to_numpy()
    rd = pars.filter(regex="^d").to_numpy()
    params = fit.model.parameters
    a = params["discrimination"]
    steps = params["steps"]
    d = -a.sum(1)[:, None] * steps
    checks["slopes"] = H.discrepancy(a, ra, criteria["calibration_parameters"])
    checks["adjacent_intercepts"] = H.discrepancy(d, rd, criteria["calibration_parameters"])
    checks["centered_steps"] = H.discrepancy(
        steps, -rd / ra.sum(1)[:, None], criteria["calibration_parameters"])
    pattern = np.asarray(cfg["pattern"], bool)
    py_constraints = bool(
        np.all(a[~pattern] == 0) and np.all(a[pattern] >= .1)
        and np.all(a[pattern] <= 5) and np.all(np.abs(steps) <= 6)
        and np.array_equal(fit.model.free_parameter_masks["discrimination"], pattern)
        and np.array_equal(fit.latent_covariance if fit.latent_covariance is not None else np.eye(2), np.eye(2)))
    pm, rm = result["Python"], result["R"]
    count_valid = pm["parameter_count"] == rm["parameter_count"] == EXPECTED_PARAMETERS
    identity = {}
    for label, metadata in (("Python", pm), ("R", rm)):
        identity[label] = bool(
            abs(metadata["AIC"] - (-2 * metadata["logLik"] + 2 * EXPECTED_PARAMETERS)) <= 1e-6
            and abs(metadata["BIC"] - (-2 * metadata["logLik"] + np.log(350) * EXPECTED_PARAMETERS)) <= 1e-6)
    payload = fit.to_dict(include_standard_errors=False)
    payload["parameters"] = H.reference_parameter_payload("GPCM", ra, rd)
    payload["latent_covariance"] = rm["covariance"]
    reference = FitResult.from_dict(payload)
    same = mirt.fscores(
        scoring_fit(reference), pd.read_csv(folder / "data.csv").to_numpy(),
        method="EAP", n_quadpts=15)
    re = pd.read_csv(folder / "fit/eap.csv")
    checks["same_parameter_EAP"] = H.discrepancy(
        same.theta, re[["F1", "F2"]], criteria["calibration_EAP"])
    checks["same_parameter_SD"] = H.discrepancy(
        same.standard_error, re[["SD1", "SD2"]], criteria["calibration_posterior_SD"])
    passed = (
        all(c["status"] == "PASS" for c in checks.values()
            if c["status"] != "MEASURED / NOT CERTIFIED")
        and bool(pm["converged"]) and bool(rm["converged"])
        and bool(rm["constraints_valid"]) and py_constraints
        and count_valid and all(identity.values())
    )
    result.update(
        status="PASS / SCOPED NUMERICAL ONLY" if passed else "FAIL",
        phase="INDEPENDENT CALIBRATION / POSITIVE TRIANGULAR EFA2D",
        constraints=dict(Python=py_constraints, R=rm["constraints_valid"]),
        parameter_count=dict(Python=pm["parameter_count"], R=rm["parameter_count"],
                             expected=EXPECTED_PARAMETERS, valid=count_valid),
        AIC_BIC_identities=identity,
        limitations="N350/J15/C5/GH15^2, fixedN(0,I), positive triangular EFA2D only. "
                    "MAP/TIF/full posterior covariance/AIC-BIC cross-engine differences measured; "
                    "no new acceptance thresholds or inferential certificate.",
    )
    H.dump(folder / "comparison.json", result)
    return result


def execute(cache, folder, expected_data_sha):
    if mirt.__version__ != "1.2.0":
        raise RuntimeError("Registered Python mirt1.2.0 required")
    if H.digest(ROOT / "validation/mirt_stage1/criteria.json") != CRITERIA_SHA:
        raise RuntimeError("Registered criteria digest changed")
    started = time.monotonic()
    ledger = dict(Python_calibration_attempts=0, R_calibration_attempts=0, Monte_Carlo=0)
    try:
        cfg, data, ids, pattern = prepare(cache, folder, expected_data_sha)
        initial = H.initial("GPCM", 15, 5, pattern)
        fixed = H.fixed_result(initial, np.eye(2), 350)
        save_python(folder / "fixed_python", fixed, data.to_numpy(), ids, cfg)
        run_r(folder, "preflight")
        preflight = H.compare(folder, py="fixed_python", r="preflight", fixed=True)
        (folder / "fixed_comparison.json").rename(folder / "preflight_comparison.json")
        if preflight["status"] != "PASS / REGISTERED NUMERICAL OUTPUTS ONLY":
            raise RuntimeError("Independent fixed-parameter preflight failed; no fits")
        dest = folder / "Python"
        dest.mkdir()
        (dest / "CALIBRATION_ATTEMPTED").write_text("1\n")
        ledger["Python_calibration_attempts"] = 1
        raw = pd.read_csv(folder / "raw.csv")
        raw.index = ids
        outcome = production_fit(
            raw, "GPCM", pattern, correlated=False, exploratory=True,
            n_quadpts=15, max_iter=1000, tol=1e-7)
        native = outcome["fit"]
        save_python(dest, native, outcome["coded"].to_numpy(), ids, cfg)
        run_r(folder, "fit")
        result = compare_calibration(folder)
        ledger["decision"] = result["status"]
    except Exception:
        if folder.exists():
            (folder / "error.log").write_text(traceback.format_exc())
        ledger["decision"] = "FAIL / EVIDENCE RETAINED"
        raise
    finally:
        if folder.exists():
            ledger.update(
                R_calibration_attempts=int((folder / "fit/CALIBRATION_ATTEMPTED").exists()),
                Python_saved_fit=int((folder / "Python/raw_fit.json").exists()),
                R_saved_fit=int((folder / "fit/metadata.json").exists()),
                seconds=time.monotonic() - started,
                run_id=os.environ.get("GITHUB_RUN_ID"),
                source_sha=os.environ.get("GITHUB_SHA"),
                criteria_sha256=CRITERIA_SHA,
                source_data_sha256=expected_data_sha,
            )
            H.dump(folder / "execution.json", ledger)
            manifest = {
                str(p.relative_to(folder)): H.digest(p)
                for p in sorted(folder.rglob("*")) if p.is_file()
                and p.name != "MANIFEST.json"
            }
            H.dump(folder / "MANIFEST.json", manifest)


def verify(folder):
    manifest = json.loads((folder / "MANIFEST.json").read_text())
    for path, expected in manifest.items():
        if H.digest(folder / path) != expected:
            raise ValueError("Evidence changed: " + path)
    return json.loads((folder / "comparison.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expected-data-sha256")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.execute == a.verify:
        p.error("Choose exactly one of --execute or --verify (never implicit fits)")
    if a.execute:
        if a.cache is None or not a.expected_data_sha256:
            p.error("--execute requires cached fixtures and prospective data hash")
        execute(a.cache, a.out, a.expected_data_sha256)
    else:
        print(json.dumps(verify(a.out), indent=2))
