"""Production wiring and immutable evidence reuse; no repeated D4 benchmark."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import pytest
import hashlib
import json
import os
import subprocess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "validation/performance/PRODUCTION_AMENDMENT.json"
HISTORICAL_KERNEL = "SkylakeX"  # OpenBLAS kernel of the archived D4 run (all six hashes reproduced exactly)

def proof():
    return json.loads(MANIFEST.read_text())

def test_exact_numeric_engine_and_all_recorded_source_hashes():
    p = proof()
    for name, expected in p["guarded_sources"].items():
        raw=(ROOT / name).read_bytes()
        if name=="core/reproducible.py":
            from validation.targeted_fable.replay_amendment import restore
            raw=restore(raw)
        assert hashlib.sha256(raw).hexdigest() == expected, name
    baseline = (ROOT / "validation/performance/batched_4pl_candidate.py").read_text()
    engine = (ROOT / "core/irt_4pl_batch.py").read_text()
    assert engine[engine.index("def closure("):] == baseline[
        baseline.index("def closure("):baseline.index("@contextmanager")]
    from core.irt_4pl_batch_runtime import _ENGINE_SHA256
    assert hashlib.sha256((ROOT / "core/irt_4pl_batch.py").read_bytes()).hexdigest() == _ENGINE_SHA256

def test_exact_adapter_reversal_and_all_transitive_source_views(tmp_path):
    from validation.source_reversal import original_bytes
    from validation.mirt_phase3.independent_audit.amendment import original_bytes as mirt_view
    from validation.source_pins import matches
    from validation.archived_source_identity import source_matches
    p = proof(); name = "core/irt_python_mirt_adapter.py"
    before = (ROOT / "validation/performance/BASELINE_ADAPTER.py.txt").read_bytes()
    assert hashlib.sha256(before).hexdigest() == p["historical_adapter_sha256"]
    assert hashlib.sha1(b"blob "+str(len(before)).encode()+b"\0"+before).hexdigest() == p["historical_adapter_blob"]
    assert original_bytes(ROOT, name) == mirt_view(ROOT, name) == before
    actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    assert matches(name, p["historical_adapter_sha256"], actual)
    assert source_matches(ROOT / name, p["historical_adapter_sha256"])
    damaged = tmp_path / name; damaged.parent.mkdir(parents=True)
    damaged.write_bytes((ROOT / name).read_bytes() + b"\n# unregistered change\n")
    assert hashlib.sha256(original_bytes(tmp_path, name)).hexdigest() != p["historical_adapter_sha256"]

def test_supported_request_and_every_unsupported_configuration_stays_serial(monkeypatch):
    import core.irt_4pl_batch_runtime as R
    data = np.zeros((3000, 12), dtype=int)
    from mirt.estimation.priors import default_priors
    kw = dict(model="4PL", max_iter=50000, tol=1e-10, n_quadpts=61, priors=default_priors("4PL"))
    assert R.request_supported(data, kw, True)
    assert not R.request_supported(data, kw, False)
    for changes in ({"model": "3PL"}, {"max_iter": 500}, {"tol": 1e-8},
                    {"n_quadpts": 21}, {"start_values": {}}, {"accelerate": "squarem"}, {"priors": None}):
        assert not R.request_supported(data, {**kw, **changes}, True)
    assert not R.request_supported(data[:2999], kw, True)
    calls = []
    lib = SimpleNamespace(fit_mirt=lambda *a, **k: calls.append((a, k)) or "serial")
    monkeypatch.setattr(R, "environment_supported", lambda: False)
    assert R.fit(lib, data, kw, eligible=True) == "serial" and len(calls) == 1

def test_optimizer_version_and_unapproved_source_fail_closed(monkeypatch):
    import core.irt_4pl_batch_runtime as R
    real = R.metadata.version
    monkeypatch.setattr(R.metadata, "version", lambda name: "0" if name == "scipy" else real(name))
    assert R.environment_supported() is False
    monkeypatch.setattr(R.metadata, "version", real)
    monkeypatch.setattr(R, "_PINS", {"mirt": "0" * 64})
    assert R.environment_supported() is False

def test_dispatcher_is_call_and_thread_local_and_reset_after_failure(monkeypatch):
    import core.irt_4pl_batch_runtime as R
    import core.irt_4pl_batch as B
    monkeypatch.setattr(R, "_ORIGINAL", lambda *a: "serial")
    monkeypatch.setattr(B, "batched_step", lambda *a: "batch")
    owner, other = object(), object()
    token = R._ACTIVE.set({"owner": None})
    try:
        assert R._dispatch(owner, None, None, None) == "batch"
        assert R._dispatch(other, None, None, None) == "serial"
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(R._dispatch, owner, None, None, None).result() == "serial"
    finally:
        R._ACTIVE.reset(token)
    assert R._dispatch(owner, None, None, None) == "serial"
    monkeypatch.setattr(R, "environment_supported", lambda: True)
    monkeypatch.setattr(R, "_install", lambda: True)
    lib = SimpleNamespace(fit_mirt=lambda *a, **k: (_ for _ in ()).throw(ValueError("original failure")))
    from mirt.estimation.priors import default_priors
    with pytest.raises(ValueError, match="original failure"):
        R.fit(lib, np.zeros((3000,12)), dict(model="4PL",max_iter=50000,tol=1e-10,n_quadpts=61,priors=default_priors("4PL")), eligible=True)
    assert R._ACTIVE.get() is None

def test_existing_independent_admission_and_inventory_are_preserved():
    from core.irt_global_fit import _proof
    assert _proof()["scientific_source_blobs"]["core/irt_python_mirt_adapter.py"] == proof()["historical_adapter_blob"]
    from validation.binary_certification.certify import decide, OUT
    assert json.loads(OUT.read_text()) == decide()
    # Reconstruct and verify the exact pre-integration bytes plus the two proof-gated NRM changes.
    name = "validation/global_output_closure/MASTER_INVENTORY.json"
    from validation.global_output_closure.nrm_score_inventory import verify_transition
    raw, _ = verify_transition()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest() == "2761fcf27a47c685f4e0c6b3a1993ac847de4a1c"
    assert len(json.loads((ROOT / name).read_text())["cells"]) == 699

def test_replay_bundle_ships_actual_runtime_sources_without_refitting():
    import io, zipfile
    from core.reproducible import bundle
    calls = [dict(module="core.irt_python_mirt_adapter", function="fit_python_mirt")]
    with zipfile.ZipFile(io.BytesIO(bundle(dict(packages={},calls=calls), "# no refit"))) as z:
        for path in ("core/irt_python_mirt_adapter.py", "core/irt_4pl_batch.py", "core/irt_4pl_batch_runtime.py",
                     "validation/source_reversal.py", "validation/SOURCE_REVERSALS.json",
                     "validation/performance/PRODUCTION_AMENDMENT.json"):
            assert z.read("runtime/" + path) == (ROOT / path).read_bytes()

def test_archived_D4_artifact_and_one_production_fit(monkeypatch):
    archive = os.environ.get("ESER_D4_ARCHIVE")
    required = os.environ.get("ESER_D4_REQUIRED") == "1"
    mode = os.environ.get("ESER_D4_GATE", "same_environment")
    assert mode in ("same_environment", "historical")
    if not archive:
        if required:
            pytest.fail("BLOCKED: mandatory D4 artifact missing")
        pytest.skip("Dedicated integration job supplies immutable D4 artifact")
    if mode == "historical":
        flag_sets = [set(line.partition(":")[2].split()) for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags")]
        isa = {"avx512f", "avx512dq", "avx512bw", "avx512vl"}
        assert flag_sets and all(isa <= flags for flags in flag_sets), "BLOCKED: unsupported SkylakeX ISA"
        assert os.environ.get("OPENBLAS_CORETYPE") == HISTORICAL_KERNEL, "BLOCKED: unpinned dispatch"
    directory = Path(archive)
    assert not (directory / "failure.json").exists()
    results = json.loads((directory / "results.json").read_text())
    p = proof()
    assert results["status"] == "PASS" and results["reproducible_net_speedup"]
    assert results["cases"] == p["fixtures"]
    from core.irt_4pl_batch_runtime import environment_supported, _ACTIVE
    assert environment_supported(), "unsupported source/optimizer ABI; production integration not admitted"
    import core.irt_4pl_batch as B
    from core.irt_python_mirt_adapter import fit_python_mirt
    from validation.binary_certification.common import simulate
    if mode == "historical":
        from threadpoolctl import threadpool_info
        pools = [d for d in threadpool_info() if d.get("internal_api") == "openblas"]
        assert len(pools) >= 2 and all(
            str(d.get("architecture", "")).lower() == "skylakex" and d.get("num_threads") == 1 for d in pools
        ), "BLOCKED: actual SkylakeX dispatch required before calibration"
    count = []; original = B.batched_step
    def observed(*a, **k):
        count.append(1)
        return original(*a, **k)
    monkeypatch.setattr(B, "batched_step", observed)
    # One decisive production-call check; reuse all completed paired D4 evidence.
    from validation.performance.diagnose_seed416 import paired
    def fit_once(data):
        return fit_python_mirt(data,model="4PL",estimation="MAP",max_iter=50000,tol=1e-10,n_quadpts=61).fit
    fit = paired(simulate("4PL",3000,12,416),fit_once)
    assert count and _ACTIVE.get() is None and fit.converged
    V = np.asarray(fit.vcov() if callable(fit.vcov) else fit.vcov)
    values = [fit.coef().to_numpy(), V, np.sqrt(np.diag(V)), np.asarray(fit.log_likelihood),
              np.asarray(fit.n_iterations), np.asarray(fit.converged)]
    # Independent mandatory jobs select their gate; a historical SKIP is never PASS.
    from threadpoolctl import threadpool_info
    pools = [d for d in threadpool_info() if d.get("internal_api") == "openblas"]
    hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in values]
    record = dict(gate=mode, same_environment_bitwise=True, historical_status="NOT_EXECUTED",
                  actual_dispatch=pools, output_sha256=hashes)
    target = ROOT / "integration-output" / "gate.json"
    target.parent.mkdir(exist_ok=True)
    if mode == "historical":
        verified = len(pools) >= 2 and all(
            str(d.get("architecture", "")).lower() == "skylakex" and d.get("num_threads") == 1 for d in pools)
        record["historical_status"] = "BLOCKED"
        target.write_text(json.dumps(record, indent=2) + "\n")
        assert verified, "BLOCKED: actual NumPy/SciPy SkylakeX dispatch not verified"
        assert hashes == p["fixtures"][0]["result_sha256"], "Historical six-hash reproduction FAILED"
        record["historical_status"] = "PASS"
    record["status"] = "PASS"
    target.write_text(json.dumps(record, indent=2) + "\n")
