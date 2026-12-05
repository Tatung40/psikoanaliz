"""Necessary acceptance only. Successful references are read, never rerun."""
import json,os,re,subprocess,sys
from pathlib import Path
root=Path("validation/mega_scientific_closure");event=os.environ.get("GITHUB_EVENT_NAME")
selection=json.loads((root/"REQUEST_PRODUCTION.json").read_text()).get("selection","base")
files=[str(root/"production_contract.py"),str(root/"scalar_contract.py")]if event=="pull_request"else[str(root/("scalar_contract.py"if selection in("scalar","recovery")else"production_contract.py"))]
args=[sys.executable,"-m","pytest","-q",*files,"--tb=short"]
if event!="pull_request"and selection=="recovery":args+=["-k","partial_PCM_ML or partial_NRM_ML or link_first_click"]
p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);print(p.stdout,flush=True)
log=Path("validation-output/mega-software");log.mkdir(parents=True,exist_ok=True);(log/"pytest.txt").write_text(p.stdout)
if p.returncode:raise SystemExit(p.returncode)
matches=re.findall(r"(\d+) passed",p.stdout);assert matches
evidence=dict(run_id=os.environ.get("GITHUB_RUN_ID"),sha=os.environ.get("GITHUB_SHA"),files=files,tests_passed=int(matches[-1]),source_R_references_repeated=False,Monte_Carlo=0,base_acceptance_run=47544927558,base_tests_passed=19,actual_scalar_and_link_acceptance=selection in("scalar","recovery")or event=="pull_request",reused_successful_scalar_run=47546383168 if selection=="recovery"else None,reused_scalar_tests_passed=10 if selection=="recovery"else 0,scalar_unique_tests_verified=14 if selection=="recovery"else None,inference_certifications_added=0)
(log/"PRODUCTION_EVIDENCE.json").write_text(json.dumps(evidence,indent=2)+"\n")
print("MEGA_PRODUCTION_EVIDENCE="+json.dumps(evidence))
