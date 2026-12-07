import gzip,json,shutil
from pathlib import Path
here=Path("validation/global_output_closure")
source=Path("validation-output/master/inventory/PLATFORM_INVENTORY.json")
with (here/"MASTER_PLATFORM_SOURCE_INVENTORY.json.gz").open("wb")as f:f.write(gzip.compress(source.read_bytes(),mtime=0))
for source,name in (("validation-output/master/inventory/SUMMARY.json","MASTER_SOURCE_CENSUS_SUMMARY.json"),("validation-output/master/final_audit/IMPORT_AUDIT.json","MASTER_IMPORT_AUDIT.json"),("validation-output/master/final_audit/PERFORMANCE.json","MASTER_PERFORMANCE.json")):shutil.copyfile(source,here/name)
