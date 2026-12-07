"""One current-source canonical generation; reuses all completed numerical evidence."""
import base64,gzip,hashlib,json,os,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/"validation/global_output_closure";OUT=ROOT/"validation-output/master/second_canonical"
def collect():
 OUT.mkdir(parents=True,exist_ok=True)
 d=json.loads((HERE/"MASTER_INVENTORY.json").read_text())
 from validation.global_output_closure.master_inventory import inventory
 source=inventory()
 assert not source["parse_errors"]
 source.update(historical699_counts=d["counts_after"],historical699_count_source="MASTER_INVENTORY.json",expanded_reviewed_output_cells=None,expanded_qualified_scope_records=json.loads((HERE/"MASTER_EXPANDED_INVENTORY.json").read_text())["qualified_scope_records"])
 raw=json.dumps(source,ensure_ascii=False,indent=2).encode()
 (HERE/"MASTER_SECOND_PLATFORM_SOURCE_INVENTORY.json.gz").write_bytes(gzip.compress(raw,mtime=0))
 summary={k:v for k,v in source.items()if k not in("source_candidates","modules","evidence_registry")}
 summary.update(source_modules=len(source["modules"]),evidence_files=len(source["evidence_registry"]),candidates_are_confirmed_defects=False)
 (HERE/"MASTER_SECOND_SOURCE_CENSUS_SUMMARY.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
 for src,name in (("SUMMARY.json","MASTER_SECOND_CURRENT_IMPORT_SUMMARY.json"),("DYNAMIC_IMPORT_REVIEW.json","MASTER_SECOND_CURRENT_IMPORT_REVIEW.json"),("TRANSITIVE_INVENTORY.json","MASTER_SECOND_CURRENT_TRANSITIVE_INVENTORY.json")):
  shutil.copyfile(ROOT/"validation-output/master/second_review"/src,HERE/name)
 review=json.loads((HERE/"MASTER_SECOND_CURRENT_IMPORT_SUMMARY.json").read_text())
 assert not review["parse_errors"] and not review["unvisited_resolved_targets"] and not review["blocking_current_production"],"Unresolved production binding requires adjudication"
 paths=["docs/UI_TECHNICAL_NOTES.md","validation/REPRODUCIBLE_ANALYSIS_INVENTORY.json"]
 paths+=["validation/global_output_closure/"+name for name in ("MASTER_INVENTORY.json","MASTER_INVENTORY.csv","MASTER_RECOVERED_CELLS.json","MASTER_EXPANDED_INVENTORY.json","MASTER_SECOND_RECOVERED_CELLS.json","MASTER_SECOND_REMAINING_CLASSIFICATION.json","MASTER_SECOND_PLATFORM_SOURCE_INVENTORY.json.gz","MASTER_SECOND_SOURCE_CENSUS_SUMMARY.json","MASTER_SECOND_CURRENT_IMPORT_SUMMARY.json","MASTER_SECOND_CURRENT_IMPORT_REVIEW.json","MASTER_SECOND_CURRENT_TRANSITIVE_INVENTORY.json")]
 manifest=dict(schema=1,source_commit=os.environ.get("GITHUB_SHA"),source_run=os.environ.get("GITHUB_RUN_ID"),preserved_original_archive_commit="265b580cc7375507d41d4492f8130fef181e3701",original_archive_manifest="MASTER_CANONICAL_ARCHIVE.json",files={})
 for name in paths:
  b=(ROOT/name).read_bytes();manifest["files"][name]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 (HERE/"MASTER_SECOND_CANONICAL_ARCHIVE.json").write_text(json.dumps(manifest,indent=2)+"\n")
 (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
 print("SECOND_CANONICAL_MANIFEST="+json.dumps(manifest),flush=True)
def emit():
 manifest=json.loads((HERE/"MASTER_SECOND_CANONICAL_ARCHIVE.json").read_text());paths=list(manifest["files"])+["validation/global_output_closure/MASTER_SECOND_CANONICAL_ARCHIVE.json"]
 for name in paths:
  b=(ROOT/name).read_bytes();sha=hashlib.sha256(b).hexdigest()
  if name in manifest["files"]:assert sha==manifest["files"][name]["sha256"]
  encoded=base64.b64encode(b).decode();chunks=[encoded[i:i+48000]for i in range(0,len(encoded),48000)]
  for i,chunk in enumerate(chunks):print("SECOND_CANONICAL_CHUNK="+json.dumps(dict(path=name,index=i,total=len(chunks),sha256=sha,bytes=len(b),base64=chunk)),flush=True)
if __name__=="__main__":
 import sys
 if sys.argv[1:] == ["emit"]:emit()
 else:collect()
