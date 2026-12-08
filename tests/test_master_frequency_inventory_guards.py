def test_scoped_frequency_records_keep_generic_parents_and_failures():
 from validation.global_output_closure.frequency_inventory import build,read
 d,_,expanded,new=build()
 assert len(d["cells"])==699 and len(new)==3 and expanded["qualified_scope_records"]==57
 assert d["counts_after"]["REQUIRES INFERENTIAL VALIDATION"]==101 and d["counts_after"]["UNSUPPORTED RUNTIME"]==48
 for r in new:
  c=next(c for c in d["cells"]if c["cell_id"]==r["historical_parent"])
  assert c["after"]=="REQUIRES INFERENTIAL VALIDATION"and r in c["qualified_inferential_scopes"]and not r["counts_as_historical_promotion"]
 p=read("MASTER_FREQUENCY_CONFIRMATION_EVIDENCE.json")["summary"]
 assert not p["all_profiles_passed"]and sum(v["passed"]for v in p["profiles"].values())==3
 assert sum(not e["passed"]for v in p["profiles"].values()for e in v["endpoints"])==6
def test_failed_software_proof_does_not_enable_inventory(monkeypatch):
 import pytest
 from validation.global_output_closure import frequency_inventory as I
 read=I.read
 def bad(n):
  d=read(n)
  if n=="MASTER_FREQUENCY_PRODUCTION_EVIDENCE.json":d["passed"]=False
  return d
 monkeypatch.setattr(I,"read",bad)
 with pytest.raises(AssertionError):I.build()
