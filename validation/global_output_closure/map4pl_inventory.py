"""Promote only the 4 original partial 4PL MAP curvature runtime cells after v3 independent R and production gates."""
import csv,json
from pathlib import Path
from validation.global_output_closure.link3pl_inventory import build as _prev
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure"
TARGETS={"IRT|4PL|MAP|regular_partial_outside_registered_inference_scope|item_%s_curvature_SE"%p for p in"abcd"}
def read(n):return json.loads((HERE/n).read_text())
def build():
 d,expanded,_=_prev();before=dict(d["counts_after"])
 assert before["REQUIRES NUMERICAL VALIDATION"]==4 and before["UNSUPPORTED RUNTIME"]==42 and before["REQUIRES INFERENTIAL VALIDATION"]==101 and expanded["qualified_scope_records"]==67
 ev=read("MAP4PL_INFORMATION_EVIDENCE.json");prod=read("MAP4PL_PRODUCTION_EVIDENCE.json")
 m=ev["models"]["partial_4PL_MAP"];assert m["passed"]and all(m["gates"].values())and ev["run"]==48178372837
 assert prod["passed"]and len(prod["tests"])==3 and all(t["outcome"]=="passed"for t in prod["tests"])and prod["new_R"]==0
 for f in("MAP4PL_FAILURE.json","MAP4PL_V2_FAILURE.json","MNRM3D_INSTANCE_FAILURE.json"):assert not read(f)["passed"]
 records=[]
 for c in d["cells"]:
  if c["cell_id"]not in TARGETS:continue
  assert c["after"]=="UNSUPPORTED RUNTIME";c["before_map4pl"]=c["after"];c["after"]="AVAILABLE WITH LIMITED EVIDENCE"
  c["reason"]="New prospectively registered partial 4PL MAP instance (data_irt4pl_ok N3000/J12, original 5% mask, default 4PL priors, D4 solver tol1e-10): native exact Louis posterior curvature agreed with an independent cold actual-mirt1.48 MAP calibration (v3 logit-coordinate SLSQP; v1/v2 harness failures preserved) and numDeriv full 48x48 covariance under unchanged gates; production, exports and replay passed. Numerical curvature SD only; no Wald/c-d inference."
  c["evidence"]="validation/global_output_closure/MAP4PL_INFORMATION_EVIDENCE.json;MAP4PL_PRODUCTION_EVIDENCE.json";c["validation_layer"]="numerical"
  records.append(dict(cell_id=c["cell_id"],stable_cell_id=c["stable_cell_id"],before="UNSUPPORTED RUNTIME",after=c["after"],new_scope=False))
 assert {r["cell_id"]for r in records}==TARGETS
 d["counts_before_map4pl"]=before;d["counts_after"]=dict(__import__("collections").Counter(c["after"]for c in d["cells"]))
 assert d["counts_after"]=={**before,"UNSUPPORTED RUNTIME":38,"AVAILABLE WITH LIMITED EVIDENCE":before["AVAILABLE WITH LIMITED EVIDENCE"]+4}
 d["map4pl_tranche"]=dict(original_runtime_recoveries=4,preserved_failures=["MAP4PL v1","MAP4PL v2","MNRM3D N350","MNRM3D N1050"],remaining=dict(numerical=4,runtime=38,inferential=101))
 return d,expanded,records
if __name__=="__main__":
 d,expanded,records=build()
 for n,v in(("MASTER_INVENTORY.json",d),("MAP4PL_RECOVERED_CELLS.json",records)):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
 with(HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig")as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"]for k in c)));w.writeheader();w.writerows(d["cells"])
 print("MAP4PL_INVENTORY="+json.dumps(dict(after=d["counts_after"],recovered=[r["cell_id"]for r in records])))
