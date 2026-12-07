def test_qualified_scope_mapping_does_not_manufacture_generic_coverage():
 from validation.global_output_closure.fourth_inventory import build
 d,old,expanded,new=build()
 assert len(d["cells"])==699 and len(new)==2 and expanded["qualified_scope_records"]==54
 assert d["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101 and d["counts_after"]["UNSUPPORTED RUNTIME"]==48
 for r in new:
  c=next(c for c in d["cells"]if c["cell_id"]==r["historical_parent"])
  assert c["after"]in("REQUIRES INFERENTIAL VALIDATION","UNSUPPORTED RUNTIME")
  assert not r["counts_as_historical_promotion"]and c["qualified_inferential_scopes"]==[r]
def test_failed_software_proof_cannot_open_qualified_inventory(monkeypatch):
 from validation.global_output_closure import fourth_inventory as I
 read=I.read
 def bad(n):
  d=read(n)
  if n=="MASTER_FOURTH_PRODUCTION_EVIDENCE.json":d["passed"]=False
  return d
 monkeypatch.setattr(I,"read",bad)
 import pytest
 with pytest.raises(AssertionError):I.build()
