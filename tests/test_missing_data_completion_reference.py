"""Tiny deterministic current-API contracts; no simulations or IRT fits."""
import json
from pathlib import Path
import pytest
from validation.missing_data_completion import compare as C

SPEC = json.loads(C.FIXTURES.read_text())


@pytest.mark.parametrize("case", SPEC["cases"], ids=lambda case: case["id"])
def test_existing_method_actual_python_contract(case):
    record, _ = C.python_case(case)
    expected = "EXPECTED REFUSAL" if case.get("expected_error") else "EXECUTED"
    assert record["status"] == expected, record


def test_missing_r_is_not_independent_success(tmp_path, monkeypatch):
    monkeypatch.setattr(C.shutil, "which", lambda name: None)
    def forbidden(*args, **kwargs):
        raise AssertionError("R cannot execute when its runtime is unavailable")
    monkeypatch.setattr(C.subprocess, "run", forbidden)
    monkeypatch.setattr(C,"_prepare_extra",lambda *args:{name:dict(Python=dict(status="NOT EXECUTED"),R=dict(status="NOT EXECUTED"),status="PENDING") for name in ("gaussian","regression")})
    protocol = tmp_path / "PROTOCOL.md"
    protocol.write_text("Unit-test operational fixture only; no R validation execution.\n")
    report = C.run(tmp_path / "pending-evidence", protocol)
    assert report["status"] == "PENDING"
    assert report["R_execution"] == "NOT EXECUTED" and "unavailable" in report["R_reason"]
    assert all(case["R"]["status"] == "NOT EXECUTED" for case in report["results"].values())
    assert not any(case["status"].startswith("PASS") for case in report["results"].values())


def test_no_existing_evidence_overwrite(tmp_path):
    protocol = tmp_path / "PROTOCOL.md"
    protocol.write_text("Operational guard only.\n")
    output = tmp_path / "existing";output.mkdir()
    original = output / "old.txt";original.write_text("Retain original evidence")
    with pytest.raises(ValueError, match="never overwritten"):
        C.run(output, protocol)
    assert original.read_text() == "Retain original evidence"


def test_base_r_only_and_preregistered_unique_fixture_scope():
    source = (C.HERE / "reference.R").read_text()
    assert "library(" not in source and "require(" not in source and "install.packages" not in source
    assert "neighbours != 1" in source and "Neighbour ties outside registered fixtures" in source
    assert "Distances and donors always use the original incomplete matrix" in source
    assert {case["method"] for case in SPEC["cases"]}=={"keep","listwise","zero","mode","median","knn"}
    assert len({case["id"] for case in SPEC["cases"]}) == len(SPEC["cases"])
    assert "no tie/general-k certification" in SPEC["acceptance"]


def test_fixed_extra_fixture_scope_has_no_random_sampling():
    gaussian=C._fixture_frame(SPEC["gaussian"])
    assert len(gaussian)==96 and gaussian[SPEC["gaussian"]["selected"]].notna().any(axis=1).sum()==95
    assert SPEC["gaussian"]["variable_types"]=={"G1":"continuous","G2":"continuous","G3":"continuous"}
    regression=C._fixture_frame(SPEC["regression"])
    assert not regression[SPEC["regression"]["predictors"]].isna().any().any()
    assert len(SPEC["regression"]["targets"])==2
