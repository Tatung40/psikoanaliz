"""Bilingual DIF research panel. Aggregate-only exports, fixed-anchor matching."""
import hashlib
import json
import io
import zipfile
import numpy as np

import pandas as pd
import streamlit as st
from core.dif_extended import analyze
from ui.i18n import current

from pathlib import Path

LABELS = json.loads((Path(__file__).parent/"locales"/"dif_extended.json").read_text(encoding="utf-8"))
NOTICE = LABELS["NOTICE"]
DETAIL = LABELS["DETAIL"]


def present(result, english):
    def label(k):
        return LABELS.get(k,(k,k))[english]
    table = result.copy()
    for col in ("method","hypothesis"):
        table[col] = table[col].map(label)
    return table.rename(columns=label)


def package(table, plan, english):
    buf = io.BytesIO()
    report = "\n\n".join(["# DIF", NOTICE[english], DETAIL[english],
                          LABELS["design"][english]+" "+json.dumps(plan,ensure_ascii=False),
                          table.to_string(index=False)])
    safe = table.copy()
    for col in safe.select_dtypes(include=["object","string"]):
        safe[col] = safe[col].map(lambda s: "'"+s if isinstance(s,str) and s.lstrip().startswith(("=","+","-","@")) else s)
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("DIF.csv",safe.to_csv(index=False).encode("utf-8-sig"))
        z.writestr("DIF.txt",report.encode())
        z.writestr("manifest.json",json.dumps(plan,ensure_ascii=False,indent=2))
    return buf.getvalue()


def render(data, items, identifier):
    en = int(current()=="en")
    def label(k):
        return LABELS.get(k,(k,k))[en]
    if data is None or data.empty:
        return
    with st.expander(label("title")):
        st.warning(NOTICE[en])
        st.caption(label("preview"))
        st.caption(DETAIL[en])
        st.caption(label("data"))
        names = [i for i in items if i in data]
        other = [i for i in data if i not in names and i!=identifier]
        groups = st.multiselect(label("groups_label"),other,key="dx_groups")
        mode = st.radio(label("design"),["batch","intersection"],format_func=label,key="dx_mode")
        adjust = st.multiselect(label("adjust"),
                                [i for i in other if i not in groups],key="dx_adjust")
        anchors = st.multiselect(label("anchors"),names,key="dx_anchors")
        targets = st.multiselect(label("targets"),
                                 [i for i in names if i not in anchors],key="dx_targets")
        methods = st.multiselect(label("methods"),["LR","Rasch"]+([] if adjust else ["CMH"]),
                                 default=["LR"],key="dx_methods")
        plan = dict(anchors=anchors,targets=targets,groups=groups,adjust=adjust,methods=methods,mode=mode)
        if not (groups and anchors and targets and methods):
            return
        h = hashlib.sha256(json.dumps(plan,sort_keys=True).encode())
        h.update(pd.util.hash_pandas_object(data[groups+adjust+anchors+targets],index=False).values.tobytes())
        key = h.hexdigest()
        if st.button(label("run"),key="dx_run"):
            st.session_state.pop("dx_result",None)
            try:
                result = analyze(data,**plan)
            except (ValueError,TypeError,ArithmeticError,RuntimeError,np.linalg.LinAlgError):
                st.error(label("error"))
                return
            st.session_state.dx_result = (key,result)
        saved = st.session_state.get("dx_result")
        if saved and saved[0]==key:
            table = present(saved[1].drop(columns=["p","holm"]),en)
            st.dataframe(table,hide_index=True)
            st.caption(label("plot"))
            st.bar_chart(table[label("statistic")])
            st.download_button(label("download"),package(table,plan,en),
                               file_name="DIF.zip",key="dx_zip")
