"""Actual qualified PCM mappings, preserving historical699 broad-scope verdicts."""
import csv,hashlib,json
from pathlib import Path
from validation.global_output_closure.third_inventory import build as previous
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
def read(n):return json.loads((HERE/n).read_text())
def build():
 d,old,expanded,_=previous();before=dict(d["counts_after"])
 from core.pcm_qualified_intervals import _proof
 p=_proof();prod=read("MASTER_FOURTH_PRODUCTION_EVIDENCE.json")
 assert prod["passed"]and prod["tests"]==5 and prod["source"]=="bcc3ab73cf8eccbb8dc4685a3fe40b0390c5da83"and prod["software"][0]["primary_fit_calls"]==2
 records=[]
 for profile,condition in(("complete","other_regular_complete"),("partial","other_regular_partial")):
  parent="|".join(("IRT","PCM","ML",condition,"item_steps_Wald_CI95"));cell=next(c for c in d["cells"]if c["cell_id"]==parent)
  name="expanded|IRT|PCM|ML|registered_N500_J8_C4_"+profile+"|item_steps_Wald_CI95"
  record=dict(cell_id=name,stable_cell_id="expanded:"+hashlib.sha256(name.encode()).hexdigest()[:20],historical_parent=parent,historical_stable_id=cell["stable_cell_id"],numerical_status="AVAILABLE WITH LIMITED EVIDENCE",inferential_status="SCOPED CERTIFIED / registered block-average coverage",production_status="TARGETED ACCEPTANCE PASS",scope=p["scope_qualification"],condition=profile,evidence="MASTER_FOURTH_PCM_COVERAGE_EVIDENCE.json;MASTER_FOURTH_PRODUCTION_EVIDENCE.json",relation="Qualified sub-scope; NOT generic historical parent closure",counts_as_historical_promotion=False)
  cell["qualified_inferential_scopes"]=[record];records.append(record)
 assert len(records)==2 and len({c["cell_id"]for c in d["cells"]})==699 and d["counts_after"]==before
 expanded["records"]+=records;expanded["qualified_scope_records"]=len(expanded["records"]);assert expanded["qualified_scope_records"]==54
 expanded["new_fourth_tranche_qualifications"]=2
 d["fourth_tranche"]=dict(numerical_promotions=0,runtime_promotions=0,inferential_promotions=0,new_qualified_inferential_scopes=2,reason="Historical other_regular scopes are broader than the registered truth/DGP; no unsupported generalization.")
 return d,old,expanded,records
if __name__=="__main__":
 d,old,expanded,records=build()
 for n,v in(("MASTER_INVENTORY.json",d),("MASTER_EXPANDED_INVENTORY.json",expanded),("MASTER_FOURTH_RECOVERED_CELLS.json",records)):
  (HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("FOURTH_ACTUAL_INVENTORY="+json.dumps(dict(historical=d["counts_after"],historical_promotions=0,new_qualified_scopes=2,expanded_nonadditive=54)))
