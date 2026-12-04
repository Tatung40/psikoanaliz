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
 poly_ready=(ROOT/"core/polytomous_observed_uncertainty.py").is_file()
 poly_proof=HERE/"ITEM_COVARIANCE_EVIDENCE.json"
 if poly_ready and poly_proof.is_file():
  pe=json.loads(poly_proof.read_text());poly_ready=pe["passed"]and all(c["passed"]for c in pe["models"].values())
 else:poly_ready=False
 for c in cells:
  c["before"]=c["after"]
  c["availability_scope"]=c["data_condition"]
  if poly_ready and c["module"]=="IRT"and c["model"]in("GRM","PCM","GPCM","NRM")and c["estimator"]=="ML"and c["data_condition"]=="other_regular_complete"and(c["output"].endswith("_SE")or c["output"]=="full_item_covariance"):
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",availability_scope="N300/J8/C4/ML/GH61/max5000/tol1e-8/oakes regular complete fits ONLY; independent numerical records at four frozen centers; no general or CI certificate.",
    reason="Existing native observed-information SE/full covariance now separately available with explicit limited numerical evidence in same observable profile; outside this profile SE/covariance stay withheld and all non-P4-C1 intervals remain withheld.",
    evidence="validation/global_output_batch3/ITEM_COVARIANCE_EVIDENCE.json")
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
