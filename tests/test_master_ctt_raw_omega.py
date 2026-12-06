"""Existing independent R outputs reused; no R or new simulation."""
import json
from pathlib import Path
import pytest
from validation.ctt_reference.python_values import fixtures
from core.reliability import compute_reliability_indices
ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.parametrize("name",("poly","binary"))
def test_raw_omega_against_archived_independent_R(name):
 proof=json.loads((ROOT/"validation/global_output_closure/MASTER_CTT_R_REFERENCE.json").read_text())
 row=next(v for v in proof["rows"]if v["fixture"]==name and v["statistic"]=="omega_raw_ml (lavaan raw CFA)")
 x=fixtures()[name];r=compute_reliability_indices(x,list(x),is_dichotomous=name=="binary")
 assert r["mcdonald_omega_raw"]is not None
 assert abs(r["mcdonald_omega_raw"]-row["r"])<=row["tolerance"]
 assert r["mcdonald_omega_raw"]!=r["mcdonald_omega"]
