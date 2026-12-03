"""Cold production-page reproduction; actual small fixture calibration, no R/MC."""
import functools,inspect,json,sys,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mirt
from core import reproducible as R
original=R.Recorder.invoke
def invoke(self,function,args,kwargs,identity=None):
    before=len(self.errors)
    try:return original(self,function,args,kwargs,identity)
    finally:
        if len(self.errors)>before:
            record={"producer_error":self.errors[before:],"consumer":identity or (function.__module__,function.__name__),"arguments":[]}
            try:
                bound=inspect.signature(function).bind(*args,**kwargs)
                for key,value in bound.arguments.items():
                    row={"name":key,"type":type(value).__module__+"."+type(value).__name__,"id":id(value),"known":id(value) in self.references,"source":self._source(value) is not None}
                    if hasattr(value,"fit"):
                        row["fit"]={"type":str(type(value.fit)),"id":id(value.fit),"known":id(value.fit) in self.references}
                    if hasattr(value,"model") and not isinstance(value.model,str):
                        row["model"]={"type":str(type(value.model)),"id":id(value.model),"known":id(value.model) in self.references}
                    record["arguments"].append(row)
            except Exception:record["debug_error"]=traceback.format_exc()
            print("PRODUCER_DIAGNOSTIC="+json.dumps(record),flush=True)
R.Recorder.invoke=invoke
from streamlit.testing.v1 import AppTest
from core.example_datasets import materialize
case=materialize("irt_006");data=case["data"][case["items"]].astype(int)
method=sys.argv[1] if len(sys.argv)>1 else "WLE"
count=[];real=mirt.fit_mirt
@functools.wraps(real)
def tracked(*a,**kw):
    count.append(kw.get("model"));return real(*a,**kw)
mirt.fit_mirt=tracked
app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=240)
for key,value in dict(raw_df=data,scored_df=data.copy(),item_cols=list(data),id_col=None,group_col=None,is_dichotomous=True,nav_page="MTK: Python mirt 2PL").items():app.session_state[key]=value
app.run()
app.radio(key="python_mirt_person_method_2PL").set_value(method).run()
app.button(key="python_mirt_start_2PL").click().run()
rec=app.session_state["_repro_history"];manifest=rec.manifest()
out=dict(method=method,exceptions=[str(e.value) for e in app.exception],errors=rec.errors,calls=[c["module"]+"."+c["function"] for c in rec.calls],download_keys=[d.key for d in app.get("download_button")],calibrations=len(count),status=manifest["status"])
print("FIRST_RUN="+json.dumps(out,ensure_ascii=False),flush=True)
Path("validation-output").mkdir(exist_ok=True)
Path("validation-output/first-run-"+method+".json").write_text(json.dumps(out,ensure_ascii=False,indent=2))
