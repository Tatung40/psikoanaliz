"""Reuse all original archived R outputs; preserve every failed record and source gate."""
import hashlib,json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
def test_original_R_archive_with_documented_reversible_boundary_source():
 from validation.gtheory_advanced.archive import audit
 p=json.loads((ROOT/"validation/global_output_closure/MASTER_GT_SOURCE_AMENDMENT.json").read_text())
 raw=(ROOT/p["archive_path"]).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==p["archive_sha256"]
 d=audit(ROOT/p["archive_path"])
 assert len(d["comparisons"])==11 and d["monte_carlo"]==0
 for i in (4,9):
  old=next(c["result"]for c in d["comparisons"]if c["case"]=="test_independent_r_reml_mappin"+str(i))
  assert old["status"]=="SAFETY REJECTION CONFIRMED"and old["singular"]and not old["converged"]
 assert d["profile_intervals"]
@pytest.mark.parametrize("name",["core/generalizability_advanced.py","validation/gtheory_advanced/archive.py","tests/test_gtheory_advanced.py","scripts/gtheory_reml.R"])
def test_extra_GT_or_auditor_edits_fail_closed(name):
 from validation.global_output_closure.master_gt_source_amendment import scoped_source_matches
 p=json.loads((ROOT/"validation/global_output_closure/MASTER_GT_SOURCE_AMENDMENT.json").read_text())
 pinned=p["source_files"][name]["from_sha256"];raw=(ROOT/name).read_bytes()
 assert scoped_source_matches(name,pinned,raw)
 assert not scoped_source_matches(name,pinned,raw+b"\n# unapproved")
 assert not scoped_source_matches(name,"0"*64,raw)
def test_unchanged_reference_and_DGP_sources_remain_exactly_pinned():
 from validation.gtheory_advanced.archive import SOURCES,AUDIT
 d=json.loads((ROOT/"validation/gtheory_advanced/evidence.json").read_text())
 p=json.loads((ROOT/"validation/global_output_closure/MASTER_GT_SOURCE_AMENDMENT.json").read_text())
 for name in SOURCES+AUDIT:
  if name in p["source_files"]:continue
  expected=d["source_sha256"].get(name,d["audit_sha256"].get(name))
  assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected


def test_new_design_reversals_restore_exact_parent_before_original_boundary_reversal():
 from validation.gtheory_designs.source_view import restore
 p=json.loads((ROOT/"validation/global_output_closure/MASTER_GT_SOURCE_AMENDMENT.json").read_text())
 for name in ("core/generalizability_advanced.py","scripts/gtheory_reml.R"):
  raw=(ROOT/name).read_bytes()
  restored=restore(name,raw)
  expected=p["source_files"][name]["to_sha256"]if name.endswith(".py")else p["source_files"][name]["from_sha256"]
  assert hashlib.sha256(restored).hexdigest()==expected
  assert not __import__("validation.global_output_closure.master_gt_source_amendment",fromlist=["x"]).scoped_source_matches(name,"0"*64,raw)
