"""Only failed cached contract on diagnostic push; mandatory PR runs every case."""
import json,os,subprocess,sys,xml.etree.ElementTree as ET
from pathlib import Path
HERE=Path("validation/mega_scientific_closure_ii");target=Path("validation-output/megaII-software");target.mkdir(parents=True,exist_ok=True)
request=json.loads((HERE/"REQUEST_PRODUCTION.json").read_text())
recovery=os.environ.get("GITHUB_EVENT_NAME")=="push"and request.get("selection")=="failed_cached_nominal_only"
selector="validation/mega_scientific_closure_ii/production_contract.py"+("::test_cached_actual_full_covariance_R_and_exports[NRM3D]"if recovery else"")
cmd=[sys.executable,"-m","pytest","-q",selector,"--import-mode=importlib","--tb=short","--junitxml="+str(target/"junit.xml")]
r=subprocess.run(cmd);tree=ET.parse(target/"junit.xml");cases=tree.findall(".//testcase");fresh=[c.get("name")for c in cases if c.find("failure")is None and c.find("error")is None and c.find("skipped")is None]
base=json.loads((HERE/"PRODUCTION_FIRST_RUN.json").read_text())if recovery else None
if recovery:assert base["tests_passed"]==5 and base["tests_total"]==6 and len(base["tests"])==5
passed=sorted(set(fresh+(base["tests"]if base else[])))
record=dict(tests_passed=len(passed),tests_total=6,tests=passed,fresh_tests_passed=len(fresh),fresh_tests_total=len(cases),models=dict(NRM=any(n.startswith("test_nominal_first_click")for n in passed)and any("NRM3D"in n for n in passed),GRM=any(n.startswith("test_GRM_first_click")for n in passed)and any("[GRM]"in n for n in passed)),new_scientific_Native_calibrations=0,new_scientific_R_calibrations=0,Monte_Carlo=0,software_primary_fit_calls=2*sum(n.startswith(("test_nominal_first_click","test_GRM_first_click"))for n in passed),reused_successful_run=47577284710 if recovery else None,current_run=os.environ.get("GITHUB_RUN_ID"))
(HERE/"PRODUCTION_EVIDENCE.json").write_text(json.dumps(record,indent=2)+"\n");print("MEGAII_PRODUCTION="+json.dumps(record))
if r.returncode:raise SystemExit(r.returncode)
assert len(cases)==len(fresh)==(1 if recovery else 6)and len(passed)==6 and all(record["models"].values())
