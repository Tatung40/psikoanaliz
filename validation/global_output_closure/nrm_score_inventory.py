"""Append only the two original frozen-score NRM numerical recoveries."""
import csv,json,math
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
TARGETS={"complete":"h699:5a6b67f30c2bc611151d","partial":"h699:fb58e213ab018a42055d"}
OLD="REQUIRES NUMERICAL VALIDATION"
NEW="AVAILABLE WITH LIMITED EVIDENCE"
def read(name):
 return json.loads((HERE/name).read_text())
def promote(d,ev):
 assert len(d["cells"])==699 and len({c["stable_cell_id"] for c in d["cells"]})==699
 before=dict(d["counts_after"])
 assert [before[k] for k in (OLD,"UNSUPPORTED RUNTIME","REQUIRES INFERENTIAL VALIDATION")]==[4,38,101]
 assert ev["source"]["run"]==50147560111 and ev["source"]["commit"]=="06763715e9a1da35026781003027130d4678a381"
 assert ev["R"]["mirt"]=="1.48" and ev["R"]["new_calibrations"]==ev["Python"]["new_calibrations"]==ev["Python"]["new_scoring"]==0
 assert ev["Python"]["p_values_certified"] is False
 assert all(a["returncode"]==0 for a in ev["execution"].values())
 records=[]
 for condition,sid in TARGETS.items():
  p=ev["Python"]["cases"][condition];r=ev["R"]["cases"][condition]
  assert len(p["X2"])==len(r["X2"])==8 and all(math.isfinite(x) for x in p["X2"]+r["X2"])
  assert max(abs(a-b) for a,b in zip(p["X2"],r["X2"]))<=1e-8
  assert all(0<=p[k]<=1e-8 for k in ("score_identity_gap","permutation_gap","G2_archive_gap"))
  assert 0<=r["center_drift"]<=1e-12
  expected=json.loads((HERE.parent/"global_output_batch4/EVIDENCE.json").read_text())["nominal"][condition]["group_counts"]
  assert p["group_counts"]==expected
  c=next(row for row in d["cells"] if row["stable_cell_id"]==sid)
  assert c["cell_id"]=="IRT|NRM|nominal_score_test|"+condition+"_nominal|item_fit_statistic" and c["after"]==OLD
  c["before_nrm_score"]=c["after"];c["after"]=NEW
  c["reason"]="Frozen N300/J8/C4 supplied-score simple grouped multinomial Pearson statistic matches scalar mirt1.48 X2; label invariant, no ordinal pooling in native statistic. Not nuisance-adjusted NRM score, no p/df/fit decision, no missing-data calibration or scoring equivalence."
  c["availability_scope"]="Registered "+condition+" frozen-center/supplied-score API nominal_x2 only; no new UI or inference."
  c["evidence"]="validation/global_output_closure/NRM_SCORE_EVIDENCE.json"
  records.append(dict(cell_id=c["cell_id"],stable_cell_id=sid,before=OLD,after=NEW,new_scope=False))
 d["counts_before_nrm_score"]=before
 d["counts_after"]=dict(Counter(c["after"] for c in d["cells"]))
 assert d["counts_after"]=={**before,OLD:2,NEW:before[NEW]+2}
 d["nrm_score_tranche"]=dict(original_numerical_recoveries=2,inferential_promotions=0,remaining=dict(numerical=2,runtime=38,inferential=101),evidence="NRM_SCORE_EVIDENCE.json")
 return d,records
def build():
 from validation.global_output_closure.map4pl_inventory import build as previous
 d,expanded,_=previous()
 d,records=promote(d,read("NRM_SCORE_EVIDENCE.json"))
 return d,expanded,records
def emit(d,records):
 for n,v in (("MASTER_INVENTORY.json",d),("NRM_SCORE_RECOVERED_CELLS.json",records)):
  (HERE/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
 with (HERE/"MASTER_INVENTORY.csv").open("w",newline="",encoding="utf-8-sig") as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for c in d["cells"] for k in c)));w.writeheader();w.writerows(d["cells"])

# Preserve the original bytes and admit only the evidence-gated canonical delta.
def verify_transition(json_bytes=None,csv_bytes=None,evidence_bytes=None,records_bytes=None):
 import copy,hashlib,io
 def payload(value,name):
  return (HERE/name).read_bytes() if value is None else value
 def blob(data):
  return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
 def encode(d):
  return (json.dumps(d,ensure_ascii=False,indent=2)+"\n").encode()
 def csv_encode(d):
  stream=io.StringIO(newline="")
  w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for c in d["cells"] for k in c)))
  w.writeheader();w.writerows(d["cells"])
  return stream.getvalue().encode("utf-8-sig")
 raw=payload(json_bytes,"MASTER_INVENTORY.json")
 csv_raw=payload(csv_bytes,"MASTER_INVENTORY.csv")
 evidence=payload(evidence_bytes,"NRM_SCORE_EVIDENCE.json")
 records_raw=payload(records_bytes,"NRM_SCORE_RECOVERED_CELLS.json")
 assert blob(evidence)=="640e8f68248397f93536438444454a35662f9539"
 current=json.loads(raw);previous=copy.deepcopy(current)
 for condition,sid in TARGETS.items():
  c=next(row for row in previous["cells"] if row["stable_cell_id"]==sid)
  assert c["before_nrm_score"]==OLD and c["after"]==NEW
  c["after"]=c.pop("before_nrm_score")
  c["reason"]="Must match actual nominal R API/null and label invariance; new statistic is not ordinary ordinal S-X2."
  c["evidence"]="validation/global_output_closure/NEXT_GAPS.md"
  c["availability_scope"]=c["data_condition"]
 previous["counts_after"]=previous.pop("counts_before_nrm_score")
 previous.pop("nrm_score_tranche")
 old_json=encode(previous);old_csv=csv_encode(previous)
 assert blob(old_json)=="2761fcf27a47c685f4e0c6b3a1993ac847de4a1c"
 assert blob(old_csv)=="6a1c78e16fb36bdf0880ea0954173a220d1d65d0"
 expected,records=promote(previous,json.loads(evidence))
 assert raw==encode(expected) and csv_raw==csv_encode(expected)
 assert records_raw==encode(records)
 return old_json,old_csv

if __name__=="__main__":
 d,_,records=build();emit(d,records)
