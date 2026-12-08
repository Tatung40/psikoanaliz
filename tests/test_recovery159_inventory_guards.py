def test_exact_three_original_runtime_changes_and_696_unchanged():
 from validation.global_output_closure import recovery159_inventory as I
 before,_,old_expanded,_=I.previous();after,expanded,new=I.build()
 a={c["cell_id"]:c for c in before["cells"]};b={c["cell_id"]:c for c in after["cells"]}
 assert a.keys()==b.keys()and len(a)==699 and len(new)==3
 assert {k for k in a if a[k]!=b[k]}==I.TARGETS
 assert expanded==old_expanded and expanded["qualified_scope_records"]==57
 assert after["counts_after"]=={**before["counts_after"],"UNSUPPORTED RUNTIME":45,"AVAILABLE WITH LIMITED EVIDENCE":212}
 assert after["counts_after"]["REQUIRES NUMERICAL VALIDATION"]==10 and after["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101
 assert all(not r["new_scope"]and r["before"]=="UNSUPPORTED RUNTIME"for r in new)
def test_science_or_production_failure_prevents_any_promotion(monkeypatch):
 import pytest
 from validation.global_output_closure import recovery159_inventory as I
 original=I.read
 for name in("RECOVERY3PL_INFORMATION_EVIDENCE.json","RECOVERY3PL_PRODUCTION_EVIDENCE.json"):
  def bad(n):
   d=original(n)
   if n==name:
    if "comparison"in d:d["comparison"]["passed"]=False
    else:d["passed"]=False
   return d
  monkeypatch.setattr(I,"read",bad)
  with pytest.raises(AssertionError):I.build()
