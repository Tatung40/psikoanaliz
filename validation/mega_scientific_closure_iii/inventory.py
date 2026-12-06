"""Promote only actual independent PASS plus actual first-click/replay acceptance; historical699."""
import json,csv
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def build():
 old=json.loads((ROOT/"validation/mega_scientific_closure_ii/INVENTORY.json").read_text())
 proof=json.loads((HERE/"GPCM_INFORMATION.json").read_text())["models"]["partial_GPCM_ML"];prod=json.loads((HERE/"PRODUCTION_EVIDENCE.json").read_text())
 assert proof["passed"]and all(proof["gates"].values())and prod["models"]["GPCM"]and prod["tests_passed"]==5
 cells=old["cells"];changes=[]
 for c in cells:
  c["before"]=c["after"]
  if c["module"]=="IRT"and c["model"]=="GPCM"and c["estimator"]=="ML"and c["data_condition"]=="other_regular_partial"and c["output"]in("item_discrimination_SE","item_steps_SE","full_item_covariance"):
   assert c["before"]=="UNSUPPORTED RUNTIME"
   scope="Observed-response GPCM ML N500/J8/C4/GH61/max1000/tol1e-8/N01/no priors; necessary same-box marginal continuation max200/120s, full32item information; actual runtime stationarity/PD/conditioning/stability required. Conditional numerical curvature only; no Wald/CI/p or missingness-mechanism claim."
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason="Actual independent R PORT/mirt probability calibration and full-information gates, then genuine first-click/download/numerical fresh-process replay/no-refit acceptance passed.",evidence="validation/mega_scientific_closure_iii/GPCM_INFORMATION.json",availability_scope=scope,validation_layer="numerical_limited")
   changes.append(dict(cell_id="|".join(str(c[k])for k in("module","model","estimator","data_condition","output")),before=c["before"],after=c["after"],scope=scope,evidence=c["evidence"]))
 keys=[tuple(c[k]for k in("module","model","estimator","data_condition","output"))for c in cells]
 assert len(keys)==len(set(keys))==699 and len(changes)==3
 before=dict(Counter(c["before"]for c in cells));after=dict(Counter(c["after"]for c in cells))
 assert after["REQUIRES INFERENTIAL VALIDATION"]==101 and after["REQUIRES NUMERICAL VALIDATION"]==61 and after["NOT APPLICABLE"]==22
 return dict(schema=1,platform_exhaustive=False,total_cells=699,counts_before=before,counts_after=after,new_limited_cells=len(changes),recovery_by_original_status=dict(Counter(c["before"]for c in changes)),inferential_cells_closed=0,avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),global_avoidable_withholding_count=None,cells=cells,recovered_cell_ids=[x["cell_id"]for x in changes],omitted_scope_manifest=old["omitted_scope_manifest"]),changes
if __name__=="__main__":
 d,changes=build()
 (HERE/"INVENTORY.json").write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n");(HERE/"RECOVERED_CELLS.json").write_text(json.dumps(changes,indent=2,ensure_ascii=False)+"\n")
 with(HERE/"INVENTORY.csv").open("w",encoding="utf-8-sig",newline="")as q:
  w=csv.DictWriter(q,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("MEGAIII_ACTUAL_COUNTS="+json.dumps({k:v for k,v in d.items()if k not in("cells","recovered_cell_ids")}))
