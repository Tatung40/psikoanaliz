"""Only exact historical cells advance after actual reference/software acceptance."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
FIELDS=("module","model","estimator","data_condition","output")
MODELS={"PCM":"MPCM2D_CFA","GPCM":"MGPCM2D_CFA","GRM":"MGRM2D_CFA","NRM":"MNRM2D_CFA"}
def build():
 old=json.loads((ROOT/"validation/global_output_batch5/INVENTORY.json").read_text());cells=old["cells"];proof=json.loads((HERE/"EVIDENCE.json").read_text())
 p=HERE/"PRODUCTION_EVIDENCE.json";prod=json.loads(p.read_text())if p.is_file()else{}
 eligible={("MIRT",m,"ML","complete",o):n for n,m in MODELS.items()if proof["models"][n]["passed"]for o in("item_SE_vector","full_item_covariance")}
 changed=[]
 for c in cells:
  c["before"]=c["after"];key=tuple(c[k]for k in FIELDS)
  if key in eligible and c["before"]=="REQUIRES NUMERICAL VALIDATION"and prod.get("passed")and eligible[key]in prod["actual_first_click"]:
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason="Full joint categorical item/rho observed information at frozen R center; actual production output/replay verified. No CI/p or sampling coverage.",
    evidence="validation/global_output_batch6/EVIDENCE.json",availability_scope=eligible[key]+": completeN500, registered pure2D/category/GH15^2/solver, zero means/unit variances, free rho; regular stationary information only.")
   changed.append(key)
 keys=[tuple(c[k]for k in FIELDS)for c in cells];assert len(keys)==len(set(keys))==699
 assert all(c["after"]==c["before"]for c in cells if c["before"]!="REQUIRES NUMERICAL VALIDATION")
 if prod.get("passed"):assert set(changed)==set(eligible)
 return dict(schema=1,platform_exhaustive=False,total_cells=699,counts_before=dict(Counter(c["before"]for c in cells)),counts_after=dict(Counter(c["after"]for c in cells)),cells=cells,eligible_cells=len(eligible),
 avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),global_avoidable_withholding_count=None,omitted_scope_manifest=old.get("omitted_scope_manifest","validation/global_output_batch5/OMITTED_SCOPES.json"))
def main():
 d=build();(HERE/"INVENTORY.json").write_text(json.dumps(d,indent=2,ensure_ascii=False)+"\n")
 with(HERE/"INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("B6_COUNTS="+json.dumps({k:v for k,v in d.items()if k!="cells"}))
if __name__=="__main__":main()
