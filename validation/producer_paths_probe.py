"""Additional actual page producers, each invocation in a new interpreter."""
import json,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core.example_datasets import registry,analysis_catalog
from tests.test_reproducible_page_reruns import _state
from streamlit.testing.v1 import AppTest
kind=sys.argv[1]
if kind=="B14":
    page=next(p for p in analysis_catalog() if "B14" in p)
    dataset=next(v.id for v in registry().values() if v.family=="irt" and v.model=="PCM" and v.level==0)
    state=_state(dataset,page);state.update(b14_model="PCM",b14_person_method="WLE")
    button="b14_run"
else:
    page="Çok Boyutlu MTK (MIRT)"
    dataset=next(v.id for v in registry().values() if v.family=="mirt" and v.model=="2PL" and v.level==0)
    state=_state(dataset,page);button="md_run"
app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240)
for k,v in state.items():app.session_state[k]=v
app.run();app.button(key=button).click().run()
rec=app.session_state["_repro_history"]
result={"path":kind,"exceptions":[str(e.value) for e in app.exception],"errors":rec.errors,"status":rec.manifest()["status"],"calls":[c["module"]+"."+c["function"] for c in rec.calls],"downloads":[d.key for d in app.get("download_button")]}
print("ADDITIONAL_FIRST="+json.dumps(result,ensure_ascii=False),flush=True)
Path("validation-output").mkdir(exist_ok=True);Path("validation-output/"+kind+".json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
