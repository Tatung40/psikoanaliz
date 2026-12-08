"""Attach 10 AMENDED qualified sub-scopes to their historical parents; historical counts unchanged."""
import csv,hashlib,json
from pathlib import Path
from validation.global_output_closure.map3pl_inventory import build as _prev
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
def read(n):return json.loads((HERE/n).read_text())
def build():
 d,expanded,_=_prev();before=dict(d["counts_after"])
 assert before["UNSUPPORTED RUNTIME"]==42 and before["REQUIRES NUMERICAL VALIDATION"]==10 and before["REQUIRES INFERENTIAL VALIDATION"]==101 and expanded["qualified_scope_records"]==57
 from core.binary_qualified_intervals import _proof
 e,_=_proof();prod=read("MASTER_BINWALD_PRODUCTION_EVIDENCE.json");orig=read("MASTER_BINWALD_CONFIRMATION_EVIDENCE.json")
 assert prod["passed"]and len(prod["tests"])==9 and all(t["outcome"]=="passed"for t in prod["tests"])and prod["reused_R_pilot_run"]==48124563912 and prod["historical_promotions"]==0
 assert orig["status"]=="INCOMPLETE — ZERO QUALIFICATION"and orig["qualified_subscopes"]==0
 records=[]
 for q in e["qualified_subscopes"]:
  assert q["passed"]and not q["counts_as_historical_promotion"]
  cell=next(c for c in d["cells"]if c["cell_id"]==q["historical_parent"]);assert cell["after"]=="UNSUPPORTED RUNTIME"
  rec=dict(cell_id=q["cell_id"],stable_cell_id="expanded:"+hashlib.sha256(q["cell_id"].encode()).hexdigest()[:20],historical_parent=q["historical_parent"],historical_stable_id=cell["stable_cell_id"],numerical_status="AVAILABLE WITH LIMITED EVIDENCE",inferential_status="AMENDED LIMITED EVIDENCE / registered block-average coverage (post-interim budget amendment; NOT independent prospective confirmation; original protocol INCOMPLETE)",production_status="TARGETED ACCEPTANCE PASS",scope=q["scope"],evidence="MASTER_BINWALD_AMENDED_EVIDENCE.json;MASTER_BINWALD_CONFIRMATION_EVIDENCE.json;MASTER_BINWALD_PRODUCTION_EVIDENCE.json",relation="Qualified sub-scope; NOT historical parent closure",counts_as_historical_promotion=False)
  cell.setdefault("qualified_inferential_scopes",[]).append(rec);records.append(rec)
 assert len(records)==10 and len({c["cell_id"]for c in d["cells"]})==699 and dict(d["counts_after"])==before
 expanded["records"]+=records;expanded["qualified_scope_records"]=len(expanded["records"]);assert expanded["qualified_scope_records"]==67
 expanded["new_binwald_amended_qualifications"]=10
 d["binwald_tranche"]=dict(numerical_promotions=0,runtime_promotions=0,inferential_promotions=0,new_qualified_scopes_amended=10,reason="Registered truth/N/J/mask only; amended (post-interim) evidence; parents unchanged.")
 return d,expanded,records
if __name__=="__main__":
 d,expanded,records=build()
 for n,v in(("MASTER_INVENTORY.json",d),("MASTER_EXPANDED_INVENTORY.json",expanded),("MASTER_BINWALD_QUALIFIED_RECORDS.json",records)):
  (HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("BINWALD_INVENTORY="+json.dumps(dict(historical=d["counts_after"],historical_promotions=0,new_amended_qualified=10,expanded_nonadditive=67)))
