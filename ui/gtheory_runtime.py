"""State of the server's pinned R packages (r_runtime.py). Visitors are informed; no page can install or change a package."""
import shutil
import subprocess

import streamlit as st

import r_runtime
from ui.presentation import essential


def render(group="lme4"):
    """Say why the R-based analysis is not available yet. Silent when it is, or when this server is not managed."""
    if not shutil.which("Rscript") or not r_runtime.managed():
        return
    try:
        state = r_runtime.state(group)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return  # unusable R: the analysis itself refuses and explains
    if state == "failed":
        st.error(essential("Sunucudaki sabitlenmiş R paketleri hazırlanamadı. REML kestirimi, yönetici sorunu giderene kadar kapalıdır; ANOVA kestirimi kullanılabilir."
                           if group == "lme4" else
                           "Sunucudaki sabitlenmiş R paketleri hazırlanamadı. Analiz, yönetici sorunu giderene kadar kapalıdır."))
    elif state != "ready":
        st.warning(essential("Sunucu, sabitlenmiş R paketlerini hazırlıyor. REML kestirimi birkaç dakika sonra kullanılabilir; ANOVA kestirimi şimdi kullanılabilir."
                             if group == "lme4" else
                             "Sunucu, sabitlenmiş R paketlerini hazırlıyor. Bu analiz birkaç dakika sonra kullanılabilir; sayfayı daha sonra yenileyin."))
