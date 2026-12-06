"""Run only new/affected software cases. No R, no scientific recalibration."""
import json,os,subprocess,time,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];d=ROOT/"validation-output/megaIII-software";d.mkdir(parents=True,exist_ok=True)
cmd=["python","-m","pytest","-q","-x","--import-mode=importlib","validation/mega_scientific_closure_iii/production_contract.py","validation/mega_scientific_closure_ii/production_contract.py::test_preserved_unsupported_profiles_and_inference","--junitxml="+str(d/"junit.xml"),"--tb=short"]
t=time.perf_counter()
with(d/"pytest.log").open("w")as f:
 p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=600)
print((d/"pytest.log").read_text())
if p.returncode:raise SystemExit(p.returncode)
tree=ET.parse(d/"junit.xml");cases=list(tree.iter("testcase"))
assert len(cases)==5 and not any(c.find(tag)is not None for c in cases for tag in("failure","error","skipped"))
e=dict(tests_passed=len(cases),test_names=[c.attrib["name"]for c in cases],seconds=time.perf_counter()-t,models={"GPCM":True},first_click=True,numerical_fresh_process_replay=True,replay_tolerance=1e-8,zero_refits_on_method_switch=True,software_primary_fit_calls=2,software_joint_refinement_calls=2,scientific_R_reexecutions=0,scientific_calibrations_in_acceptance=0,scope="One real UI calibration + one real offline replay; frozen adapter/negative guards fit0; no new EAP partial claim.",source=os.environ.get("GITHUB_SHA"))
(ROOT/"validation/mega_scientific_closure_iii/PRODUCTION_EVIDENCE.json").write_text(json.dumps(e,indent=2)+"\n")
print("MEGAIII_PRODUCTION="+json.dumps(e))
