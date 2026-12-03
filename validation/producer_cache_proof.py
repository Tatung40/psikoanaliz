"""Reproduce a cached *real* person output whose earlier producer recording failed."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tests.binary_methods_frozen import archived,install_cache
from core import reproducible as R
from ui.reproducible_capture import begin
from ui.irt_python_library_view import _person_table
import streamlit as st
import mirt
data,_=archived("2PL");real=install_cache()
try:
    st.session_state.clear()
    parent=begin("MTK: Python mirt 2PL")
    outcome=R.public_call("core.irt_python_mirt_adapter","fit_python_mirt",data.to_numpy(),model="2PL",n_quadpts=61)
    R.finish()
    saved={"key":("same-data-and-fit-settings",),"outcome":outcome}
    # Recreate a genuine failed historical capture: opaque outcome was not imported.
    orphan=begin("MTK: Python mirt 2PL")
    people=_person_table(saved,data.to_numpy(),"2PL",method="WLE")
    R.finish()
    assert orphan.errors and id(people) not in orphan.references
    # A later run has the actual calibration producer, but sees the earlier cache.
    recovered=begin("MTK: Python mirt 2PL",previous=parent)
    R.displayed(outcome)
    assert id(outcome) in recovered.references
    after=_person_table(saved,data.to_numpy(),"2PL",method="WLE")
    R.finish()
    result={"opaque_type":type(outcome).__module__+"."+type(outcome).__name__,"consumer":"core.irt_binary_methods.person_scores","original_error":orphan.errors,"original_person_id":id(people),"recovered_person_id":id(after),"restored_fit_reference":recovered.references[id(outcome)],"after_errors":recovered.errors,"after_status":recovered.manifest()["status"],"cached_without_producer":id(after) not in recovered.references}
    print("CACHE_PROOF="+json.dumps(result,ensure_ascii=False),flush=True)
    Path("validation-output/cache-proof.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
finally:mirt.fit_mirt=real;st.session_state.clear()
