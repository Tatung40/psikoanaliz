"""Numerical gap closure: archived external-package comparisons (Policy D).

Asserts only the pre-registered numerical agreements in
validation/evidence/dif_gap_closure/COMPARISON.json.
No Monte Carlo, no tolerance relaxation, no inferential claims.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "validation/evidence/dif_gap_closure/COMPARISON.json"


def test_gap_closure_archive_exists_and_passes_supported_claims():
    assert EVIDENCE.is_file(), "gap-closure archive missing"
    d = json.loads(EVIDENCE.read_text())
    assert d["raju"]["status"] == "PASS"
    assert d["raju"]["aligned_max_abs"] < 1e-12
    assert d["lr_nonuniform"]["status"] == "PASS"
    assert d["lr_nonuniform"]["max_abs"] < 1e-11
    assert d["ordinal"]["status"] == "PASS"
    assert d["ordinal"]["max_abs"] < 1e-8
    assert d["mantel"]["status"] == "PASS"
    assert d["mantel"]["max_abs"] < 1e-12
    # Crossing remains FAIL — do not claim certification
    assert d["crossing"]["status"] == "FAIL"
    # Withheld outputs stay withheld
    assert d["raju"].get("p_withheld") is True


def test_versions_recorded():
    d = json.loads(EVIDENCE.read_text())
    assert d["versions"]["difR"] == "6.1.0"
    assert d["versions"]["mirt"] == "1.48"
    assert "difNLR" in d["versions"]
    assert "coin" in d["versions"]
