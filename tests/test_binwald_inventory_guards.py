def test_ten_amended_subscopes_and_unchanged_historical_counts():
 from validation.global_output_closure import binwald_inventory as I
 a,_,_=I._prev();b,expanded,new=I.build()
 assert a["counts_after"]==b["counts_after"]and len(new)==10 and expanded["qualified_scope_records"]==67
 assert all(not r["counts_as_historical_promotion"]and"NOT independent"in r["inferential_status"]for r in new)
 changed={c["cell_id"]for c,o in zip(b["cells"],a["cells"])if c!=o}
 assert changed=={r["historical_parent"]for r in new}and all(c["after"]==o["after"]for c,o in zip(b["cells"],a["cells"]))
def test_production_or_original_record_failure_blocks(monkeypatch):
 import pytest
 from validation.global_output_closure import binwald_inventory as I
 real=I.read
 for name,key,val in(("MASTER_BINWALD_PRODUCTION_EVIDENCE.json","passed",False),("MASTER_BINWALD_CONFIRMATION_EVIDENCE.json","status","PASS")):
  def bad(n,name=name,key=key,val=val):
   z=real(n)
   if n==name:z[key]=val
   return z
  monkeypatch.setattr(I,"read",bad)
  with pytest.raises(AssertionError):I.build()
