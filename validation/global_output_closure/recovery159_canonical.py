"""Actual canonical source evidence and exact bytes; no scientific reruns."""
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];H=ROOT/"validation/global_output_closure"
def read(n):return json.loads((H/n).read_text())
def write(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
def collect():
 actual=json.loads((ROOT/"validation-output/recovery159_software/PRODUCTION_EVIDENCE.json").read_text())
 assert actual==read("RECOVERY3PL_PRODUCTION_EVIDENCE.json")and actual["passed"]
 d=read("MASTER_INVENTORY.json");new=read("RECOVERY159_RECOVERED_CELLS.json");ledger=read("RECOVERY159_CPU_LEDGER.json")
 assert d["counts_after"]["UNSUPPORTED RUNTIME"]==45 and len(new)==3
 from validation.global_output_closure.master_inventory import inventory as source_inventory
 source=source_inventory();assert not source["parse_errors"]
 write("RECOVERY159_SOURCE_CENSUS_SUMMARY.json",dict(source_candidate_count=source["source_candidate_count"],source_modules=len(source["modules"]),semantic_review_complete=False,candidates_are_confirmed_defects=False,platform_exhaustive=False,full_graph_uploaded=False))
 imports=json.loads((ROOT/"validation-output/master/second_review/SUMMARY.json").read_text())
 assert not imports["parse_errors"]and not imports["unvisited_resolved_targets"]and not imports["blocking_current_production"]
 write("RECOVERY159_CURRENT_IMPORT_SUMMARY.json",imports)
 pending=[c for c in d["cells"]if c["after"]in("REQUIRES NUMERICAL VALIDATION","UNSUPPORTED RUNTIME","REQUIRES INFERENTIAL VALIDATION")]
 assert len(pending)==156
 write("RECOVERY159_REMAINING_CLASSIFICATION.json",dict(original_total=159,remaining=156,counts=dict(numerical=10,runtime=45,inferential=101),records=pending,no_new_scopes=True))
 state=read("RECOVERY159_STATE.json");state.update(phase="READY_FOR_PR",canonical_source=os.environ["GITHUB_SHA"],canonical_run=os.environ["GITHUB_RUN_ID"],scientifically_validated_awaiting_merge=[r["cell_id"]for r in new],fully_certified_merged=[],original_inventory_merged=dict(numerical=10,runtime=48,inferential=101),original_inventory_after_branch_validation=dict(numerical=10,runtime=45,inferential=101),production_passed=True,production_run=48060048590,remaining_CPU_seconds=ledger["remaining_CPU_seconds"],reserved_CPU_seconds=0,next="Archive exact canonical bytes; required PR CI/review/expected-head squash/main verification; then original156 recovery.")
 write("RECOVERY159_STATE.json",state)
 text=f"""# Three ORIGINAL runtime cells recovered on the development branch
Original inventory before 10 numerical /48 runtime /101 inferential; after branch validation 10/45/101 (156 unresolved). All699 IDs preserved:310validated/212limited/10numerical/45runtime/101inferential/13undefined/8NA. Expanded57 unchanged, NON-additive; no new scopes. Fully merged recoveries remain0 until actual eligible merge.
Only partial3PL ML a/b/c observed-information curvature SD: N3000/J12/binary/GH61/N01/max_iter1000/tol1e-8, strict original parameter bounds, actual runtime score/PD/condition/stability/likelihood guards. No frequentist coverage, Wald/CI, MAP,4PL or missingness-mechanism certification. Partial3PL person EAP stays WITHHELD;2PL proof is not substituted.
Independent mirt1.48 cold direct SLSQP calibration reused; full36 cross-covariance via two Richardson score Jacobians. Hessian is the derivative of the independently verified analytic score, not a surrogate covariance. MaxSEgap1.3486145880e-6/stdcov4.1037735453e-6/prob7.2164496601e-16; all unchanged gatesPASS. First240CPU limit retained, no repeat calibration.
Science runs48014294883 and48015765545 actual newCPU261.339440909; cumulative{ledger['total_spent_CPU_seconds']:.9f},remaining{ledger['remaining_CPU_seconds']:.9f} of7200. No reset;0Nativefit/1independentRcalibration/0MC. Completed R information20.495902116CPU. Raw item-only16146454016 BEFOREsummary16148670209.
Actual production48060048590/source1289f43a0abb2648acb70d5286b24271217ac007:3PASS109.375941s, frozen actual R matrices/full-summary equality, immutable fit, bounds/stationarity/scope refusals, genuinefirstclick/WordCSVXLSXZIP/scripts/fresh-process numericreplay1e-8/no-refit onrerun/methodswitch.2necessary software fitcalls separate from scientific budget. No R or coverageMC repeated.
Remaining numerical:6linking require genuine independent regular fullform ML covariance;2partialMNRM activebound;2nominalscore null/reference unresolved. Remaining runtime:11partial3PL/4PL curvature restrictions,31inference-dependent Wald,3generalGTheory;101inferential original foundations unchanged. Preserve all historical failures,4PL142/148FAIL,D001,c6,original265b580 and fivepriorcanonicalmanifests.
Main eb02109 all3mandatoryCI GREEN. New PR/main verification pending. GLOBAL SCIENTIFIC CLOSURE:NO.
"""
 (H/"RECOVERY159_REPORT.md").write_text(text)
 names=["docs/UI_TECHNICAL_NOTES.md","validation/REPRODUCIBLE_ANALYSIS_INVENTORY.json"]+["validation/global_output_closure/"+n for n in("MASTER_INVENTORY.json","MASTER_INVENTORY.csv","RECOVERY159_RECOVERED_CELLS.json","RECOVERY159_STATE.json","RECOVERY159_REPORT.md","RECOVERY159_SOURCE_CENSUS_SUMMARY.json","RECOVERY159_CURRENT_IMPORT_SUMMARY.json","RECOVERY159_REMAINING_CLASSIFICATION.json")]
 manifest=dict(source=os.environ["GITHUB_SHA"],run=os.environ["GITHUB_RUN_ID"],preserved_original_commit="265b580cc7375507d41d4492f8130fef181e3701",prior_manifests={n:hashlib.sha256((H/n).read_bytes()).hexdigest()for n in("MASTER_CANONICAL_ARCHIVE.json","MASTER_SECOND_CANONICAL_ARCHIVE.json","MASTER_THIRD_CANONICAL_ARCHIVE.json","MASTER_FOURTH_CANONICAL_ARCHIVE.json","MASTER_FREQUENCY_CANONICAL_ARCHIVE.json")},files={})
 for n in names:
  b=(ROOT/n).read_bytes();manifest["files"][n]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),git_blob_sha1=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest())
 write("RECOVERY159_CANONICAL_ARCHIVE.json",manifest);print("RECOVERY159_CANONICAL_MANIFEST="+json.dumps(manifest),flush=True)
if __name__=="__main__":collect()
