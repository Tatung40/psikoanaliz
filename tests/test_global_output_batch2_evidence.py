"""Immutable R evidence, original negative gates and exact declared inventory."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"validation/global_output_batch2"
def test_rsm_actual_reference_is_frozen_and_only_numerical():
 raw=(BASE/"RSM_EVIDENCE.json").read_bytes()
 assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()=="3682680b3bc05c7ab80b59007178f8846e0e7e3b"
 a=json.loads(raw)
 assert a["provenance"]["run"]==47098527297
 assert a["provenance"]["protocol"]=="2002136997f9869dce452f10653b450fad4607bc"
 assert a["report"]["passed"] and a["report"]["calibrations"]==a["report"]["Monte_Carlo"]==0
 assert a["report"]["R"]["mirt"]=="1.48"
 assert a["report"]["sigma"]!=1
 for name,content in a["files"].items():assert hashlib.sha256(content.encode()).hexdigest()==a["sha256"][name]
 for name in("MAP","ML","EAPsum"):assert all(a["report"]["methods"][name]["checks"].values())

def test_failed_wle_original_convergence_gates_not_promoted():
 a=json.loads((BASE/"WLE_AGGREGATE.json").read_text())
 assert a["passed"] is False and a["item_calibrations"]==a["Monte_Carlo"]==0
 for case in a["cases"].values():
  assert case["passed"] is False and case["gates"]["convergence_KKT"]is False
 assert a["cases"]["M255_fixed"]["R"]["convergence_code_counts"]["3"]==3
 assert a["cases"]["EFA_fixed"]["R_KKT_max"]>1e-5
 assert (BASE/"WLE_FAILED_REFERENCE.json").is_file()

def test_explicit_inventory_counts_unique_and_canonical():
 from validation.global_output_batch2.inventory import build,STATUSES
 current=build();saved=json.loads((BASE/"INVENTORY.json").read_text())
 assert current==saved
 assert sum(saved["counts_after"].values())==saved["total_cells"]
 assert len(saved["cells"])==699
 assert saved["platform_exhaustive"]is False and saved["global_avoidable_withholding_count"]is None
 for row in saved["cells"]:assert row["after"]in STATUSES and row["reason"] and(ROOT/row["evidence"]).is_file()
