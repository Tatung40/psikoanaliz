"""Promote only the 6 original 3PL HB/SL link SE/covariance numerical cells after new-instance R and production gates."""
import csv,json
from pathlib import Path
from validation.global_output_closure.binwald_inventory import build as _prev
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
TARGETS={"Equating|3PL|%s|matched_anchor_complete|%s"%(m,o)for m in("Haebara","Stocking-Lord")for o in("link_SE_A","link_SE_B","link_covariance_AB")}
def read(n):return json.loads((HERE/n).read_text())
def build():
 d,expanded,_=_prev();before=dict(d["counts_after"])
 assert before["REQUIRES NUMERICAL VALIDATION"]==10 and before["UNSUPPORTED RUNTIME"]==42 and before["REQUIRES INFERENTIAL VALIDATION"]==101 and expanded["qualified_scope_records"]==67
 ev=read("LINK3PL_INSTANCE_EVIDENCE.json");prod=read("LINK3PL_PRODUCTION_EVIDENCE.json")
 assert ev["forms"]["passed"]and ev["models"]["3PL"]["passed"]and all(v["passed"]and all(v["gates"].values())for v in ev["models"]["3PL"]["methods"].values())and ev["run"]==48165692094
 assert prod["passed"]and len(prod["tests"])==4 and all(t["outcome"]=="passed"for t in prod["tests"])and prod["new_R"]==0
 for f in("MASTER_THIRD_LINK3PL_FAILURE.json","MAP4PL_FAILURE.json","MNRM3D_INSTANCE_FAILURE.json"):assert not read(f)["passed"]
 records=[]
 for c in d["cells"]:
  if c["cell_id"]not in TARGETS:continue
  assert c["after"]=="REQUIRES NUMERICAL VALIDATION";c["before_link3pl"]=c["after"];c["after"]="AVAILABLE WITH LIMITED EVIDENCE"
  c["reason"]="New prospectively registered independent matched complete 3PL ML form pair (N6000/J8, LINK3PL_INSTANCE_PROTOCOL.json): full within-form ML covariance and HB/SL delta link SE/covariance passed unchanged gates against actual mirt1.48 and equateIRT2.5.2; production 3PL link route accepted. Registered profile only; numerical; no CI/coverage. Earlier failed pairs preserved."
  c["evidence"]="validation/global_output_closure/LINK3PL_INSTANCE_EVIDENCE.json;LINK3PL_PRODUCTION_EVIDENCE.json";c["validation_layer"]="numerical"
  records.append(dict(cell_id=c["cell_id"],stable_cell_id=c["stable_cell_id"],before="REQUIRES NUMERICAL VALIDATION",after=c["after"],new_scope=False))
 assert {r["cell_id"]for r in records}==TARGETS
 d["counts_before_link3pl"]=before;d["counts_after"]=dict(__import__("collections").Counter(c["after"]for c in d["cells"]))
 assert d["counts_after"]=={**before,"REQUIRES NUMERICAL VALIDATION":4,"AVAILABLE WITH LIMITED EVIDENCE":before["AVAILABLE WITH LIMITED EVIDENCE"]+6}
 d["link3pl_tranche"]=dict(original_numerical_recoveries=6,failed_new_instances=["MAP4PL (4 runtime)","MNRM3D (2 numerical)"],remaining=dict(numerical=4,runtime=42,inferential=101))
 return d,expanded,records
if __name__=="__main__":
 d,expanded,records=build()
 for n,v in(("MASTER_INVENTORY.json",d),("LINK3PL_RECOVERED_CELLS.json",records)):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("LINK3PL_INVENTORY="+json.dumps(dict(after=d["counts_after"],recovered=[r["cell_id"]for r in records])))
