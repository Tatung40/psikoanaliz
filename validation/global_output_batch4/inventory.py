"""Advance only the existing699 cells after actual production acceptance."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def build():
 old=json.loads((ROOT/"validation/global_output_batch3/INVENTORY.json").read_text());cells=old["cells"]
 p=json.loads((HERE/"EVIDENCE.json").read_text());view=(ROOT/"ui/irt_python_library_view.py").read_text()
 ready=(HERE/"PRODUCTION_EVIDENCE.json").is_file()and json.loads((HERE/"PRODUCTION_EVIDENCE.json").read_text()).get("passed")is True
 for c in cells:
  c["before"]=c["after"]
  if ready and c["before"]=="REQUIRES NUMERICAL VALIDATION"and c["data_condition"]=="regular_complete_outside_registered_inference_scope"and c["module"]=="IRT"and c["model"]=="1PL_fixed"and c["estimator"]=="MAP"and c["output"]=="item_b_curvature_SE"and p["models"]["1PL_fixed"]["passed"]:
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason="Actual native inverse-posterior-Hessian SD, independently matched at archived fixed-a center. No sampling SE/CI claim; common/free-a MAP gates FAILED and stay withheld.",
    availability_scope="fixed-a1PL MAP N1000/J10 GH61/max1000/tol1e-8; regular complete fits only. Independent record at one frozen center.",evidence="validation/global_output_batch4/EVIDENCE.json")
  if ready and c["before"]=="REQUIRES NUMERICAL VALIDATION"and c["output"]=="equated_score_SEE"and c["data_condition"]=="registered_frequency_input"and c["module"]=="Equating"and c["estimator"]=="kernel_EG"and all(r["passed"]for r in p["kernel"].values()):
   c.update(after="AVAILABLE AND VALIDATED",reason="Actual kequate1.6.4 analytical independent-EG SEE for three kernels matched registered frequency fixture; same table/plot/exports/replay. Conditional on bandwidth, no interval-coverage claim.",evidence="validation/global_output_batch4/EVIDENCE.json")
  if ready and c["before"]=="REQUIRES NUMERICAL VALIDATION"and c["output"]=="item_fit_statistic"and c["module"]=="IRT"and c["estimator"]=="nominal_G2"and all(r["passed"]for r in p["nominal"].values()):
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason="Nominal label-invariant grouped deviance matches actual mirt itemfit G2 at supplied cached EAP scores. No ordinal pooling, df/p/fit decisions. Partial case is fixed-score API only, not missing-data calibration/scoring equivalence or new partial UI.",
    availability_scope="N300/J8/C4 frozen-center/fixed-score numerical references; complete NRM UI and nominal_g2 supplied-score API; partial input only in supplied-score API.",evidence="validation/global_output_batch4/EVIDENCE.json")
 keys=[tuple(c[k]for k in("module","model","estimator","data_condition","output"))for c in cells]
 assert len(keys)==len(set(keys))==699
 assert all(c["after"]==c["before"]for c in cells if c["before"]!="REQUIRES NUMERICAL VALIDATION")
 if ready:assert sum(c["after"]!=c["before"]for c in cells)==4
 return dict(schema=1,platform_exhaustive=False,total_cells=699,counts_before=dict(Counter(c["before"]for c in cells)),counts_after=dict(Counter(c["after"]for c in cells)),cells=cells,
  avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),global_avoidable_withholding_count=None)
def main():
 d=build();(HERE/"INVENTORY.json").write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n")
 with(HERE/"INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(d["cells"][0]));w.writeheader();w.writerows(d["cells"])
 print("B4_COUNTS="+json.dumps({k:v for k,v in d.items()if k!="cells"}))
if __name__=="__main__":main()
