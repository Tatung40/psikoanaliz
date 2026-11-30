"""Shared "Analiz Betikleri" component: one button beside the exports opens the scripts in a modal dialog.

No fit, code execution, network call or install. The dialog shows only scripts that actually exist for this run:
the generated Python replay (same bytes as the .py/ZIP downloads) and, where the recorded engine itself runs an R
script, that R script from the repository (listed in the run manifest). Nothing is appended below the results.
The button lives in a fragment, so opening, copying or closing reruns only this component, never the analysis.
"""
import streamlit as st
from core.reproducible import ROOT as ROOT_DIR
from ui.reproducible_capture import bundle, python_code, replay_manifest

TITLE = "Analiz Betikleri"


def r_scripts(manifest):
    """R scripts the recorded engine really executes (manifest runtime files ending in .R)."""
    out = []
    for relative in sorted(manifest.get("runtime_sha256", {})):
        path = ROOT_DIR / relative
        if relative.endswith(".R") and path.is_file():
            out.append((relative, path.read_text(encoding="utf-8")))
    return out


@st.dialog(TITLE, width="large")
def _dialog(python, rs, manifest):
    names = ["Python"] + (["R"] if rs else []) + ["Paketler ve ayarlar"]
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["Python"]:
        st.code(python, language="python", line_numbers=True)
    if rs:
        with tabs["R"]:
            for relative, text in rs:
                st.markdown(f"**{relative.split('/')[-1]}**")
                st.code(text, language="r", line_numbers=True)
    with tabs["Paketler ve ayarlar"]:
        st.json(manifest, expanded=False)


@st.fragment
def _bar(python, rs, manifest, payload):
    c1, c2, c3 = st.columns(3)
    if c1.button(TITLE, key="repro_scripts", icon=":material/code:", use_container_width=True):
        _dialog(python, rs, manifest)
    c2.download_button(".py indir", python, "analysis.py", "text/x-python", key="repro_py", on_click="ignore",
                       use_container_width=True)
    c3.download_button("Veri + kod + mevcut motor — ZIP indir", payload, "psikoanaliz-analysis.zip", "application/zip",
                       key="repro_zip", on_click="ignore", use_container_width=True)


def render(recorder):
    if recorder is None or not recorder.calls:
        return
    manifest = replay_manifest(recorder)
    python = python_code(manifest)
    if not python:
        from core.reproducible import PREFLIGHT_ONLY
        if any(call.get("function") not in PREFLIGHT_ONLY for call in recorder.calls):
            st.caption("Bu analiz için yeniden üretim betiği oluşturulamadı.")
        return
    _bar(python, r_scripts(manifest), manifest, bundle(manifest, python))
