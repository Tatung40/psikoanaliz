"""Only exact historical cells advance after actual production/replay acceptance."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
FIELDS=("module","model","estimator","data_condition","output")
def build():
 old=json.loads((ROOT/"validation/global_output_batch4/INVENTORY.json").read_text());cells=old["cells"]
 proof=json.loads((HERE/"EVIDENCE.json").read_text())
 path=HERE/"PRODUCTION_EVIDENCE.json";accept=json.loads(path.read_text())if path.is_file()else{}
 eligible={}
 for model in("1PL_common","2PL"):
  if proof["prior"]["passed"]and proof["binary"][model]["passed"]:
   for output in("item_a_curvature_SE","item_b_curvature_SE"):
    eligible[("IRT",model,"MAP","regular_complete_outside_registered_inference_scope",output)]="Actual existing inverse posterior Hessian SD; correct lognormal prior reference at archived center. LIMITED same profile only, no sampling SE or CI."
 for model,key in(("MRasch2D_CFA","MIRT"),("M2PL2D_CFA","MIRT_M2PL")):
  if proof.get(key,{}).get("passed"):
   for output in("full_item_covariance","item_SE_vector"):
    eligible[("MIRT",model,"ML","complete",output)]="Full joint item/rho observed information at one archived stationary center; latent means0/variances1 fixed. LIMITED N500/J15/2D pure7+8/GH15/max1000/tol1e-7 complete; no CI/p or universal sampling validity."
 changed=[]
 for cell in cells:
  cell["before"]=cell["after"];key=tuple(cell[k]for k in FIELDS)
  if key in eligible and cell["before"]=="REQUIRES NUMERICAL VALIDATION"and accept.get("passed")is True:
   cell.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason=eligible[key],evidence="validation/global_output_batch5/EVIDENCE.json",availability_scope=eligible[key])
   changed.append(key)
 keys=[tuple(c[k]for k in FIELDS)for c in cells];assert len(keys)==len(set(keys))==699
 assert all(c["after"]==c["before"]for c in cells if c["before"]!="REQUIRES NUMERICAL VALIDATION")
 if accept.get("passed"):assert set(changed)==set(eligible)
 return dict(schema=1,platform_exhaustive=False,total_cells=699,counts_before=dict(Counter(c["before"]for c in cells)),counts_after=dict(Counter(c["after"]for c in cells)),cells=cells,
  newly_identified_avoidable_withholding_before_integration=len(eligible),avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),
  global_avoidable_withholding_count=None,omitted_scope_manifest="validation/global_output_batch5/OMITTED_SCOPES.json")
def main():
 d=build();(HERE/"INVENTORY.json").write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n")
 fields=list(dict.fromkeys(k for c in d["cells"]for k in c))
 with(HERE/"INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(d["cells"])
 print("B5_COUNTS="+json.dumps({k:v for k,v in d.items()if k!="cells"}))
if __name__=="__main__":main()
