"""Read frozen Actions artifacts only. No fitting, scoring or scientific promotion."""
import hashlib, json
from pathlib import Path
root=Path("cached-campaign")
files={str(p.relative_to(root)):p.read_text() for p in root.rglob("*") if p.is_file() and p.suffix in {".json",".csv",".log",".R"}}
from validation.mirt_cfa_phase1 import runner as C
import copy
original=json.loads(files["report.json"])
report=copy.deepcopy(original)
report["models"]={name:C.compare(root/name) for name in C.MODELS}
report["status"]="PASS / SCOPED NUMERICAL ONLY" if all(v["status"].startswith("PASS") for v in report["models"].values()) else "FAIL / RETAINED EVIDENCE"
report["postprocessing_new_calibrations"]=0
report["postprocessing_source_sha256"]=C.digest(C.HERE/"runner.py")
files["original_execution_report.json"]=files["report.json"]
files["report.json"]=json.dumps(report,ensure_ascii=False,indent=2)+"\n"

# Preserve reusable estimates/settings/data; bulky curves, all-person rows and full logs remain in the original immutable artifact.
skip=("eap.csv","map.csv","posterior_covariance.csv","information.csv","probabilities.csv","grid_probabilities.csv","raw_fit.json")
kept={k:v for k,v in files.items() if k.endswith(".json") and not k.endswith(("comparison.json","report.json","raw_fit.json")) or k.endswith(".csv") and not k.endswith(skip) and not any(s in k for s in ("information","probabilities"))}
kept["report.json"]=files["report.json"]
archive=dict(report=report,files=kept,sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in kept.items()},external_files_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()},provenance=dict(run_id=46639368436,head="3d32e62c34f4b0e3d7ca6c16039843a6c306d743",artifact_id=15483993423,artifact_zip_sha256="fdddfae3e92497a698de549aea5310a89c51fa698f8da98feb4cb44f7cb08f2a",all_person_rows_and_curves="Preserved in original artifact; no refit"))
print("CFA_PHASE1_ARCHIVE="+json.dumps(archive,ensure_ascii=False,separators=(",",":")))
for name,text in files.items():
 if name.endswith(("error.log","stderr.log")) and text.strip(): print("FROZEN_DIAGNOSTIC="+json.dumps({"file":name,"tail":text[-3000:]}))
