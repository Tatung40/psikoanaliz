"""Advance only executed reference + actual production cells in historical699."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def build():
 old=json.loads((ROOT/"validation/mega_scientific_closure/INVENTORY.json").read_text());A=json.loads((HERE/"NOMINAL_INFORMATION.json").read_text())["models"]["NRM"];B=json.loads((HERE/"GRM_INFORMATION.json").read_text())["models"]["partial_GRM_ML"];E=json.loads((HERE/"GRM_EAP.json").read_text())["models"]["GRM"];prod=json.loads((HERE/"PRODUCTION_EVIDENCE.json").read_text())
 assert prod["tests_passed"]==6 and prod["models"]["NRM"]and prod["models"]["GRM"]
 assert all(r["passed"]and all(r["gates"].values())for r in(A,B,E))
 cells=old["cells"];changes=[]
 for c in cells:
  c["before"]=c["after"];ref=None
  if c["module"]=="MIRT"and c["model"]=="MNRM3D_CFA"and c["estimator"]=="ML"and c["data_condition"]=="complete"and c["output"]in("item_SE_vector","full_item_covariance"):
   assert c["before"]=="REQUIRES NUMERICAL VALIDATION";ref="NOMINAL_INFORMATION.json";scope="CompleteN350/J12/C4/pure3D4+4+4/GH15^3/max3000/tol1e-9/zero means/unitvars/threefreecorrelations; regular stationary actual runtime only. Frozen Native center vs independent R information; no end-to-end R calibration certificate."
  elif c["module"]=="IRT"and c["model"]=="GRM"and c["estimator"]=="ML"and c["data_condition"]=="other_regular_partial"and c["output"]in("item_discrimination_SE","item_thresholds_SE","full_item_covariance"):
   assert c["before"]=="UNSUPPORTED RUNTIME";ref="GRM_INFORMATION.json";scope="Observed-responseN500/J8/C4/GH61/max1000/tol1e-8/N01/ML/no priors, original masks/bounds/fullinformation; actual runtime stationarity/PD/stability required. Native EAP fixed-parameter R comparison, explicit blank suppression."
  if ref:
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason="Independent actual R numerical gates and genuine first-click/export/numerical replay production contracts passed; conditional numerical curvature only. No Wald/CI/p/coverage promotion.",evidence="validation/mega_scientific_closure_ii/"+ref,availability_scope=scope,validation_layer="numerical_limited")
   changes.append(dict(cell_id="|".join(str(c[k])for k in("module","model","estimator","data_condition","output")),before=c["before"],after=c["after"],scope=scope,evidence=c["evidence"]))
 keys=[tuple(c[k]for k in("module","model","estimator","data_condition","output"))for c in cells];assert len(keys)==len(set(keys))==699
 before=dict(Counter(c["before"]for c in cells));after=dict(Counter(c["after"]for c in cells))
 assert len(changes)==5 and after["REQUIRES INFERENTIAL VALIDATION"]==101 and after["NOT APPLICABLE"]==22
 return dict(schema=1,platform_exhaustive=False,total_cells=699,counts_before=before,counts_after=after,new_limited_cells=5,recovery_by_original_status=dict(Counter(c["before"]for c in changes)),inferential_cells_closed=0,avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),global_avoidable_withholding_count=None,cells=cells,recovered_cell_ids=[c["cell_id"]for c in changes],omitted_scope_manifest=old["omitted_scope_manifest"]),changes
if __name__=="__main__":
 d,changes=build();(HERE/"INVENTORY.json").write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n");(HERE/"RECOVERED_CELLS.json").write_text(json.dumps(changes,indent=2,ensure_ascii=False)+"\n")
 with(HERE/"INVENTORY.csv").open("w",encoding="utf-8-sig",newline="")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("MEGAII_ACTUAL_COUNTS="+json.dumps({k:v for k,v in d.items()if k not in("cells","recovered_cell_ids")}))
