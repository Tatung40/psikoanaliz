"""Exact known-object dependency remapping; one archived fit API lookup, zero optimization."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tests.binary_methods_frozen import archived,install_cache
from core import reproducible as R
from ui.reproducible_capture import begin
from ui.irt_python_library_view import _person_table
import streamlit as st,mirt
data,_=archived("2PL");real=install_cache()
try:
    st.session_state.clear();parent=begin("identity-probe")
    out=R.public_call("core.irt_python_mirt_adapter","fit_python_mirt",data.to_numpy(),model="2PL",n_quadpts=61)
    R.finish();saved={"key":("same",),"outcome":out}
    counts=[]
    for method in ("WLE","MAP","WLE"):
        rec=begin("identity-probe",previous=parent)
        try:
            R.displayed(out)
            _person_table(saved,data.to_numpy(),"2PL",method=method)
        finally:R.finish()
        counts.append(sum(c["function"]=="fit_python_mirt" for c in rec.calls))
        parent=rec
    result={"expected":int(sys.argv[1]),"recorded_fit_calls":counts,"errors":rec.errors}
    print("IDENTITY_CHAIN="+json.dumps(result),flush=True)
    assert counts[-1]==int(sys.argv[1]),result
    assert not rec.errors
finally:mirt.fit_mirt=real;st.session_state.clear()
