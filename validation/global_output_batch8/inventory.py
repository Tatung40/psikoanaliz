"""Reuse all699 cells; no duplicate cell for an optional optimizer continuation."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
FIELDS=("module","model","estimator","data_condition","output")
def build():
 old=json.loads((ROOT/"validation/global_output_batch7/INVENTORY.json").read_text());e=json.loads((HERE/"EVIDENCE.json").read_text());p=HERE/"PRODUCTION_EVIDENCE.json";prod=json.loads(p.read_text())if p.is_file()else{};cells=old["cells"];changes=[]
 for c in cells:
  c["before"]=c["after"]
  if c["module"]=="MIRT"and c["model"]=="MRasch3D_CFA"and c["estimator"]=="ML"and c["data_condition"]=="complete"and c["output"]in("item_SE_vector","full_item_covariance")and e["models"]["Rasch"]["passed"]and prod.get("Rasch_adapter"):
   assert c["before"]=="REQUIRES NUMERICAL VALIDATION"
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason="One prospectively affine-conditioned R Hessian at original archived center passes original gates; original failed unconditioned R evidence retained. Complete regular stationary GH15^3 joint item/three-correlation curvature only; no CI/p/coverage.",evidence="validation/global_output_batch8/EVIDENCE.json",availability_scope="CompleteN350/J15/C2/pure3D5+5+5/GH15^3/ML/max1000/tol1e-7/fixedzero means/unit variances/three free correlations; regular stationary only.");changes.append(tuple(c[k]for k in FIELDS))
   if not prod.get("Rasch_first_click",{}).get("uncertainty_available",False):c["reason"]+=" Actual native cold first-click score/N="+str(prod.get("Rasch_first_click",{}).get("score_per_person"))+">1e-5: its uncertainty is WITHHELD. Conditional regular-stationary API/frozen-center and shared exports only."
 keys=[tuple(c[k]for k in FIELDS)for c in cells];assert len(keys)==len(set(keys))==699
 assert len(changes)in(0,2)
 return dict(schema=1,platform_exhaustive=False,total_cells=699,counts_before=dict(Counter(c["before"]for c in cells)),counts_after=dict(Counter(c["after"]for c in cells)),cells=cells,new_limited_cells=len(changes),avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),global_avoidable_withholding_count=None,omitted_scope_manifest=old["omitted_scope_manifest"])
def main():
 d=build();(HERE/"INVENTORY.json").write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("B8_COUNTS="+json.dumps({k:v for k,v in d.items()if k!="cells"}))
if __name__=="__main__":main()
