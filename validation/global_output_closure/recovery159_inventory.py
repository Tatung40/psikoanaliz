"""Reduce only three ORIGINAL runtime rows after actual R and production gates."""
import collections,csv,json
from pathlib import Path
from validation.global_output_closure.frequency_inventory import build as previous
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
TARGETS={"IRT|3PL|ML|regular_partial_outside_registered_inference_scope|item_"+p+"_curvature_SE"for p in("a","b","c")}
def read(n):return json.loads((HERE/n).read_text())
def build():
 d,old,expanded,_=previous();before=dict(d["counts_after"]);assert before["UNSUPPORTED RUNTIME"]==48 and before["REQUIRES NUMERICAL VALIDATION"]==10 and before["REQUIRES INFERENTIAL VALIDATION"]==101
 science=read("RECOVERY3PL_INFORMATION_EVIDENCE.json");prod=read("RECOVERY3PL_PRODUCTION_EVIDENCE.json");archive=read("RECOVERY3PL_PRODUCTION_ARCHIVE.json")
 assert science["comparison"]["passed"]and all(science["comparison"]["gates"].values())and science["new_scopes"]==0
 assert prod["passed"]and len(prod["tests"])==3 and all(t["outcome"]=="passed"for t in prod["tests"])
 assert prod["software_primary_fit_calls"]==2 and prod["actual_R_full36_covariance_comparison"]and prod["fresh_process_numeric_replay"]and prod["replay_tolerance"]==1e-8 and prod["no_refit_on_rerun_and_method_switch"]
 assert prod["scientific_R_reexecutions"]==prod["new_coverage_MC"]==prod["scientific_budget_charge"]==prod["new_scopes"]==0
 assert archive["source"]=="1289f43a0abb2648acb70d5286b24271217ac007"and archive["run"]==48060048590
 records=[]
 for c in d["cells"]:
  if c["cell_id"]not in TARGETS:continue
  assert c["after"]=="UNSUPPORTED RUNTIME"
  before_row=dict(c);c["before_recovery159"]=c["after"];c["after"]="AVAILABLE WITH LIMITED EVIDENCE"
  c["reason"]="Independent cold mirt1.48 direct observed-ML calibration and full36 observed score-Jacobian covariance passed unchanged gates; actual production, exports and fresh replay passed. Only N3000/J12/GH61/ML/max1000/tol1e-8/N01 partial binary profile with runtime stationarity/PD/conditioning/stability/interior guards. Numerical curvature SD only; no sampling coverage/Wald/MAP/4PL/EAP promotion."
  c["evidence"]="validation/global_output_closure/RECOVERY3PL_INFORMATION_EVIDENCE.json;RECOVERY3PL_PRODUCTION_EVIDENCE.json"
  c["validation_layer"]="numerical"
  records.append(dict(cell_id=c["cell_id"],stable_cell_id=c["stable_cell_id"],before="UNSUPPORTED RUNTIME",after=c["after"],scope=c["reason"],new_scope=False,evidence=c["evidence"]))
 assert len(records)==3 and {r["cell_id"]for r in records}==TARGETS
 d["counts_before_recovery159"]=before;d["counts_after"]=dict(collections.Counter(c["after"]for c in d["cells"]))
 assert d["counts_after"]=={**before,"UNSUPPORTED RUNTIME":45,"AVAILABLE WITH LIMITED EVIDENCE":212}
 assert len(d["cells"])==699 and expanded["qualified_scope_records"]==57
 d["recovery159_tranche"]=dict(original_runtime_recoveries=3,numerical_promotions=0,inferential_promotions=0,new_scopes=0,remaining=dict(numerical=10,runtime=45,inferential=101),evidence="RECOVERY159_RECOVERED_CELLS.json")
 return d,expanded,records
if __name__=="__main__":
 d,expanded,records=build()
 assert expanded==read("MASTER_EXPANDED_INVENTORY.json"),"No scope expansion"
 for n,v in(("MASTER_INVENTORY.json",d),("RECOVERY159_RECOVERED_CELLS.json",records)):
  (HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("RECOVERY159_INVENTORY="+json.dumps(dict(before=[10,48,101],after=[10,45,101],recovered=records,new_scopes=0)))
