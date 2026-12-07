def test_twenty_six_disjoint_third_recoveries_and_old_scopes_untouched():
 from validation.global_output_closure.third_inventory import build
 d,old,expanded,new=build()
 assert len(new)==26 and len(old)==71 and len(d["cells"])==699
 assert all(x["before"]=="REQUIRES NUMERICAL VALIDATION"and x["after"]=="AVAILABLE WITH LIMITED EVIDENCE"for x in new)
 expected={x["cell_id"]for x in new}
 assert all(c["after"]==c["before_third_tranche"]for c in d["cells"]if c["cell_id"]not in expected)
 assert d["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101 and d["counts_after"]["UNSUPPORTED RUNTIME"]==48
 assert expanded["qualified_scope_records"]==52 and expanded["independent_output_total"]is None
 assert not d["platform_exhaustive"]and d["global_avoidable_count"]is None
def test_failed_independent_reference_cannot_promote_inventory(monkeypatch):
 from validation.global_output_closure import third_inventory as I
 original=I.read
 def bad(n):
  p=original(n)
  if n=="MASTER_THIRD_ZSTD_EVIDENCE.json":p["passed"]=False
  return p
 monkeypatch.setattr(I,"read",bad)
 import pytest
 with pytest.raises(AssertionError):I.build()
