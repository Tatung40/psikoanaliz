"""Phase 2 MIRT–R evidence integrity (no fitting): archive hashes, protocol/criteria pins, privacy of real data."""
import json
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parents[1] / "validation/mirt_cfa_phase2"
EVIDENCE = HERE / "EVIDENCE.json"


@pytest.fixture(scope="module")
def archive():
    return json.loads(EVIDENCE.read_text())


def test_archive_integrity_and_pins(archive):
    pytest.importorskip("mirt")
    from validation.mirt_cfa_phase2.runner import audit
    result = audit(EVIDENCE)
    assert result["integrity"] == "PASS" and result["new_calibrations"] == 0
    assert set(archive["report"]["fixed"]) == set(archive["report"]["cases"])
    assert all(v["status"].startswith("PASS") for v in archive["report"]["fixed"].values())   # preflight before calibration


def test_real_data_person_rows_and_responses_are_never_archived(archive):
    real = {c for c in archive["report"]["cases"] if c.startswith(("M255", "Nihai"))}
    banned = {"data.csv", "raw.csv", "ids.csv", "eap.csv", "map.csv", "posterior_covariance.csv"}
    for name in archive["files"]:
        parts = Path(name).parts
        top, leaf = parts[0], parts[-1]
        assert not (top in real and (leaf in banned or leaf.endswith(".log"))), name
    dim = json.loads((HERE / "dimensionality.json").read_text())
    assert set(dim) >= {"M255", "Nihai"} and all("rows" not in dim[k] for k in ("M255", "Nihai"))


def test_statuses_are_reported_not_promoted(archive):
    models = archive["report"]["models"]
    assert set(models) == set(archive["report"]["cases"])
    for case, rec in models.items():
        if rec["status"].startswith("PASS"):
            assert rec["Python"]["converged"] and rec["R"]["converged"], case
            for name in ("MAP", "posterior_covariance", "TIF"):
                assert rec["checks"][name]["status"] == "MEASURED / NOT CERTIFIED", (case, name)
