"""Generate exact nonoverlapping Batch3 census from the preserved Batch2 frontier."""
import json,csv
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def build():
 baseline=json.loads((ROOT/"validation/global_output_batch2/INVENTORY.json").read_text())
 cells=json.loads(json.dumps(baseline["cells"]))
 proof=json.loads((HERE/"SEE_EVIDENCE.json").read_text())
 eligible=bool(proof["passed"]and(ROOT/"core/equating_uncertainty.py").is_file())
 view=(ROOT/"ui/equating_view.py").read_text()
 eligible=eligible and 'tab["SEE (analitik, EG)"] = eg_linear_see(fx, fy)'in view
 for c in cells:
  c["before"]=c["after"]
  if(c["module"],c["model"],c["estimator"],c["data_condition"],c["output"])==("Equating","observed_score","EG_linear","registered_frequency_input","equated_score_SEE")and eligible:
   c.update(after="AVAILABLE AND VALIDATED",reason="Actual equate2.0.9 analytic EG-linear SEE matched at all21 scores of both existing equal/unequal-N fixtures; runtime attached to actual table/exports. Numerical implementation only, no CI-coverage certificate.",evidence="validation/global_output_batch3/SEE_EVIDENCE.json")
 keys=[tuple(c[k]for k in("module","model","estimator","data_condition","output"))for c in cells]
 assert len(keys)==len(set(keys))==699
 assert all((ROOT/c["evidence"]).is_file()for c in cells)
 return dict(schema=1,platform_exhaustive=False,inventory_kind="Same699 declared Batch2 cells; no global Cartesian census or inferential promotion",total_cells=699,
  counts_before=dict(Counter(c["before"]for c in cells)),counts_after=dict(Counter(c["after"]for c in cells)),cells=cells,
  avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),
  global_avoidable_withholding_count=None)
def main():
 d=build();(HERE/"INVENTORY.json").write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n")
 with(HERE/"INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(d["cells"][0]));w.writeheader();w.writerows(d["cells"])
 print("B3_INVENTORY_COUNTS="+json.dumps({k:v for k,v in d.items()if k!="cells"}))
if __name__=="__main__":main()
