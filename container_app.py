"""Single Streamlit process per container. Serialize runs including native subprocesses."""
from pathlib import Path
import threading

import streamlit as st


@st.cache_resource
def admission():
    return threading.BoundedSemaphore(1)


# Bound heavy work for every routed module. Rerun/stop exceptions release the slot.
with admission():
    path = Path(__file__).with_name("app.py")
    exec(compile(path.read_bytes(), str(path), "exec"), globals())
