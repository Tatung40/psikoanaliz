def test_exact_six_numerical_changes():
 from validation.global_output_closure import map4pl_inventory as I
 a,_,_=I._prev();b,_,new=I.build()
 A={c["cell_id"]:c for c in a["cells"]};B={c["cell_id"]:c for c in b["cells"]}
 assert {k for k in A if A[k]!=B[k]}==I.TARGETS and len(new)==4 and b["counts_after"]["UNSUPPORTED RUNTIME"]==38
def test_failed_gate_blocks(monkeypatch):
 import pytest
 from validation.global_output_closure import map4pl_inventory as I
 real=I.read
 def bad(n):
  z=real(n)
  if n=="MAP4PL_PRODUCTION_EVIDENCE.json":z["passed"]=False
  return z
 monkeypatch.setattr(I,"read",bad)
 with pytest.raises(AssertionError):I.build()
