"""Verify authorized PR301 transition and the exact current merged inventory."""
import json
import hashlib
import subprocess
from pathlib import Path
OLD = "2761fcf27a47c685f4e0c6b3a1993ac847de4a1c"
NEW = "a46c53a22f3f5d33487c359be66f3956ef50d80a"
COMMIT = "00c02bd8ff02ea381b7e26766573218d484d19e0"
PATH = "validation/global_output_closure/MASTER_INVENTORY.json"
def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
old_raw = subprocess.check_output(["git","show",OLD])
new_raw = subprocess.check_output(["git","show",COMMIT+":"+PATH])
assert blob(old_raw)==OLD and blob(new_raw)==NEW
old,new = json.loads(old_raw),json.loads(new_raw)
assert len(old["cells"])==len(new["cells"])==699
expected = {"h699:5a6b67f30c2bc611151d","h699:fb58e213ab018a42055d"}
changed = set()
for a,b in zip(old["cells"],new["cells"],strict=True):
    assert a["stable_cell_id"]==b["stable_cell_id"]
    if a==b:
        continue
    changed.add(a["stable_cell_id"])
    assert a["stable_cell_id"] in expected
    assert a["after"]=="REQUIRES NUMERICAL VALIDATION"
    assert b["after"]=="AVAILABLE WITH LIMITED EVIDENCE"
    allowed={"after","reason","evidence","availability_scope","before_nrm_score"}
    assert {k:v for k,v in a.items() if k not in allowed}=={k:v for k,v in b.items() if k not in allowed}
    assert b["before_nrm_score"]==a["after"]
assert changed==expected
# Exact authorized metadata from the immutable PR301 merged inventory.
assert "counts_before_nrm_score" not in old and "nrm_score_tranche" not in old
assert new["counts_before_nrm_score"]==old["counts_after"]
assert new["nrm_score_tranche"]==json.loads("{\"original_numerical_recoveries\":2,\"inferential_promotions\":0,\"remaining\":{\"numerical\":2,\"runtime\":38,\"inferential\":101},\"evidence\":\"NRM_SCORE_EVIDENCE.json\"}")
authorized_metadata={"counts_before_nrm_score","nrm_score_tranche"}
assert {k:v for k,v in old.items() if k not in ("cells","counts_after")}=={k:v for k,v in new.items() if k not in {"cells","counts_after"}|authorized_metadata}
counts=old["counts_after"].copy()
counts["REQUIRES NUMERICAL VALIDATION"]-=2
counts["AVAILABLE WITH LIMITED EVIDENCE"]+=2
assert counts==new["counts_after"]
# PR merge checkout must include the authorized main inventory, byte for byte.
assert blob(Path(PATH).read_bytes())==NEW
print("PR301 inventory reconciled: 2 authorized NRM changes, 697 unchanged records")
