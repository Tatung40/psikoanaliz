"""Fail closed on any change beyond the independently verified scalar correction."""
import hashlib,json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
def test_scalar_amendment_reverses_to_original_locked_blob():
 from validation.global_output_closure.master_dif_source_amendment import restore_approved_dif,blob,BASELINE
 raw=(ROOT/"core/dif_classical.py").read_bytes()
 original=restore_approved_dif(raw)
 assert blob(original)==BASELINE
 assert b"def _nagelkerke_delta("not in original and b"def _nagelkerke_delta("in raw
@pytest.mark.parametrize("mutation",["extra","LR","scalar"])
def test_unapproved_extra_dif_edits_are_refused(mutation):
 from validation.global_output_closure.master_dif_source_amendment import restore_approved_dif
 raw=(ROOT/"core/dif_classical.py").read_bytes()
 changed=raw+b"\n# unapproved"if mutation=="extra"else raw.replace(b"chi2.sf(lr_u, 1)",b"chi2.sf(lr_u, 2)",1)if mutation=="LR"else raw.replace(b"np.expm1",b"np.exp",1)
 assert changed!=raw
 with pytest.raises(AssertionError):restore_approved_dif(changed)
def test_digest_reachability_remains_exact():
 from validation.source_pins import matches
 from validation.global_output_closure.master_dif_source_amendment import BASELINE,CURRENT
 assert matches("core/dif_classical.py",BASELINE,CURRENT)
 assert matches("core/dif_classical.py",BASELINE,BASELINE)
 assert not matches("core/dif_classical.py",BASELINE,"0"*40)
def test_independent_reference_bytes_and_gates_unchanged():
 p=json.loads((ROOT/"validation/global_output_closure/MASTER_DIF_SCALAR_SOURCE_AMENDMENT.json").read_text())
 r=p["independent_R_reference"];raw=(ROOT/r["path"]).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==r["sha256"]
 assert r["rows"]==225 and r["relative_tolerance"]==1e-12 and r["absolute_tolerance"]==1e-300
 assert len(json.loads(raw)["rows"])==225 and r["new_R_runs"]==0
