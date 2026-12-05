"""Preserve historical699, advance only actual passing/available complete3D cells."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
FIELDS=("module","model","estimator","data_condition","output")
NAMES={"Rasch":"MRasch3D_CFA","2PL":"M2PL3D_CFA","PCM":"MPCM3D_CFA","GPCM":"MGPCM3D_CFA","GRM":"MGRM3D_CFA"}
def build():
 old=json.loads((ROOT/"validation/global_output_batch6/INVENTORY.json").read_text());cells=old["cells"];e=json.loads((HERE/"EVIDENCE.json").read_text());p=HERE/"PRODUCTION_EVIDENCE.json";prod=json.loads(p.read_text())if p.is_file()else{}
 eligible={("MIRT",model,"ML","complete",output):name for name,model in NAMES.items()if e["models"][name]["passed"]for output in("item_SE_vector","full_item_covariance")};changed=[]
 for c in cells:
  c["before"]=c["after"];key=tuple(c[k]for k in FIELDS)
  if key in eligible and c["before"]=="REQUIRES NUMERICAL VALIDATION"and prod.get("passed")and eligible[key]in prod["actual_adapter_models"]:
   c.update(after="AVAILABLE WITH LIMITED EVIDENCE",reason="Independent frozen-center full joint item/three-correlation observed information; actual native adapter/shared exports and binary/categorical first-click numerical replay. No CI/p or sampling coverage.",evidence="validation/global_output_batch7/EVIDENCE.json",availability_scope=eligible[key]+": completeN350/J15/pure3D5+5+5/GH15^3/ML/max1000/tol1e-7/mean0/unit variances/three free correlations; regular stationary only.")
   changed.append(key)
   if eligible[key]=="2PL":c["reason"]+=" Actual default cold fixture score/N1.62025e-5>1e-5: its new uncertainty stays withheld; fixed-center/regular native API and shared exports only."
  elif c["module"]=="MIRT"and c["model"]=="MRasch3D_CFA"and c["data_condition"]=="complete"and c["output"]in("item_SE_vector","full_item_covariance"):
   c["reason"]="Actual R Richardson stability0.002567>0.001 at near-zero M9 intercept; original failed raw evidence retained. WITHHELD, no repeat attempt."
   c["evidence"]="validation/global_output_batch7/RASCH_FAILURE_AUDIT.json"
 keys=[tuple(c[k]for k in FIELDS)for c in cells];assert len(keys)==len(set(keys))==699
 assert all(c["after"]==c["before"]for c in cells if c["before"]!="REQUIRES NUMERICAL VALIDATION")
 if prod.get("passed"):assert set(changed)==set(eligible)
 return dict(schema=1,platform_exhaustive=False,total_cells=699,counts_before=dict(Counter(c["before"]for c in cells)),counts_after=dict(Counter(c["after"]for c in cells)),cells=cells,eligible_cells=len(eligible),avoidable_withholding_within_this_inventory=sum(c["after"]=="AVOIDABLE WITHHOLDING"for c in cells),global_avoidable_withholding_count=None,omitted_scope_manifest=old.get("omitted_scope_manifest","validation/global_output_batch5/OMITTED_SCOPES.json"))
def main():
 d=build();(HERE/"INVENTORY.json").write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("B7_COUNTS="+json.dumps({k:v for k,v in d.items()if k!="cells"}))
if __name__=="__main__":main()
