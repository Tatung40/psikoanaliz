"""Qualified frequency scopes only; historical699 broad cells retain their verdicts."""
import csv,hashlib,json
from pathlib import Path
from validation.global_output_closure.fourth_inventory import build as previous
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
def read(n):return json.loads((HERE/n).read_text())
def build():
 d,old,expanded,_=previous();before=dict(d["counts_after"])
 from core.frequency_qualified_intervals import _proof
 p=read("MASTER_FREQUENCY_PRODUCTION_EVIDENCE.json")
 assert p["passed"]and p["tests"]==6 and p["source"]=="0509db9aad9d38ad6288d027c9a92098db21ac19"and p["software"][0]["firstclick_bootstrap_calls"]==1 and p["replay"][0]["actual_numeric_replay"]
 records=[]
 for kind,N in(("linear",300),("linear",1000),("equipercentile",1000)):
  _proof(kind,N);parent="Equating|observed_score|SG_"+kind+"|registered_frequency_input|equated_score_CI95";cell=next(c for c in d["cells"]if c["cell_id"]==parent)
  name="expanded|Equating|observed_score|SG_"+kind+"|registered_joint8_N"+str(N)+"_bootstrap64|equated_score_CI95"
  record=dict(cell_id=name,stable_cell_id="expanded:"+hashlib.sha256(name.encode()).hexdigest()[:20],historical_parent=parent,historical_stable_id=cell["stable_cell_id"],numerical_status="AVAILABLE WITH LIMITED EVIDENCE",inferential_status="SCOPED CERTIFIED / registered pointwise coverage",production_status="TARGETED ACCEPTANCE PASS",scope="Only paired iid samples from P(i,j) proportional to 2+(3i+5j+ij) mod7, i,j=0..7; specified N and 64 bootstrap SD normal intervals. All eight registered pointwise endpoints passed. Not simultaneous/universal coverage; other scopes failed.",N=N,method="SG_"+kind,evidence="MASTER_FREQUENCY_CONFIRMATION_EVIDENCE.json;MASTER_FREQUENCY_PRODUCTION_EVIDENCE.json",relation="Qualified sub-scope; NOT generic historical parent closure",counts_as_historical_promotion=False)
  cell.setdefault("qualified_inferential_scopes",[]).append(record);records.append(record)
 assert len(records)==3 and len({c["cell_id"]for c in d["cells"]})==699 and d["counts_after"]==before
 expanded["records"]+=records;expanded["qualified_scope_records"]=len(expanded["records"]);assert expanded["qualified_scope_records"]==57
 expanded["new_frequency_qualifications"]=3
 d["frequency_tranche"]=dict(numerical_promotions=0,runtime_promotions=0,inferential_promotions=0,new_qualified_inferential_scopes=3,reason="Exact registered paired population/N/method scopes; historical generic parents remain pending.")
 return d,old,expanded,records
if __name__=="__main__":
 d,old,expanded,records=build()
 for n,v in(("MASTER_INVENTORY.json",d),("MASTER_EXPANDED_INVENTORY.json",expanded),("MASTER_FREQUENCY_RECOVERED_CELLS.json",records)):
  (HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("FREQUENCY_ACTUAL_INVENTORY="+json.dumps(dict(historical=d["counts_after"],historical_promotions=0,new_qualified_scopes=3,expanded_nonadditive=57)))
