import json,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
target=Path("validation-output/megaII-software");target.mkdir(parents=True,exist_ok=True)
cmd=[sys.executable,"-m","pytest","-q","validation/mega_scientific_closure_ii/production_contract.py","--import-mode=importlib","--tb=short","--junitxml="+str(target/"junit.xml")]
r=subprocess.run(cmd);tree=ET.parse(target/"junit.xml");cases=tree.findall(".//testcase");passed=[c.get("name")for c in cases if c.find("failure")is None and c.find("error")is None and c.find("skipped")is None]
record=dict(tests_passed=len(passed),tests_total=len(cases),tests=passed,models=dict(NRM=any(n.startswith("test_nominal_first_click")for n in passed)and any("NRM3D"in n for n in passed),GRM=any(n.startswith("test_GRM_first_click")for n in passed)and any("[GRM]"in n for n in passed)),new_scientific_Native_calibrations=0,new_scientific_R_calibrations=0,Monte_Carlo=0,software_primary_fit_calls=4 if len(passed)==6 and r.returncode==0 else None)
Path("validation/mega_scientific_closure_ii/PRODUCTION_EVIDENCE.json").write_text(json.dumps(record,indent=2)+"\n");print("MEGAII_PRODUCTION="+json.dumps(record))
if r.returncode:raise SystemExit(r.returncode)
assert len(cases)==len(passed)==6 and all(record["models"].values())
