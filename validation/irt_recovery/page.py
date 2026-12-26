"""Isolated Streamlit host for the actual IRT panel, locale and download hooks."""
import pandas as pd
import streamlit as st
from validation.irt_recovery import cases, natural
from ui import i18n, presentation
from ui.irt_python_library_view import render

i18n.install()
presentation.install()
i18n.render_language_selector(st)
model = st.query_params.get("model","GRM")
if model == "GRM":
    x = cases.CASES["grm_masked_120x5x3_blank"][-1]()
elif model == "3PL":
    x = natural.CASES["3pl_1000x10_4"][-1]()
else:
    raise ValueError(model)
data = pd.DataFrame(x,columns=[f"I{j}" for j in range(x.shape[1])])
data["identity"] = ["=1+1"]+[str(i) for i in range(1,len(data))]
render(data,id_col="identity",model=model)
