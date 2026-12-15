"""Bilingual (TR/EN) Licences and Academic Credits page. Shows the repository's notice files verbatim; no legal advice."""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FILES = [("LICENSE", "LICENSE"), ("COPYRIGHT_NOTICE.md", "COPYRIGHT_NOTICE.md"), ("THIRD_PARTY_LICENSES.md", "THIRD_PARTY_LICENSES.md"),
         ("licenses/DISTRIBUTION_NOTICE.md", "DISTRIBUTION_NOTICE.md"), ("licenses/upstream/ADAPTED_GPL_CODE.md", "ADAPTED_GPL_CODE.md"),
         ("licenses/third_party/streamlit-1.68.0/NOTICES", "STREAMLIT_FRONTEND_NOTICES.txt"),
         ("licenses/third_party/freetype-2.14.3/FTL.TXT", "FREETYPE_FTL.txt"), ("REFERENCES.md", "REFERENCES.md"), ("CITATION.cff", "CITATION.cff")]
TEXT = {
    "Türkçe": dict(
        title="Lisanslar ve Akademik Atıflar",
        intro="Bu uygulamanın kendi kodu GPL-3.0-or-later; birleşik dağıtım GPL-3.0-only koşullarına tabidir. Daha önce MIT ile verilen izinler geçerlidir. "
              "Üçüncü taraf bileşenler kendi lisanslarına tabidir. Aşağıdaki metinler depodaki özgün bildirimlerdir (İngilizce).",
        credits="Akademik atıflar", source="Kaynak kod", files="Lisans ve bildirim dosyaları",
        js="Tarayıcıya gönderilen arayüz bileşenleri (ör. elkjs 0.12.1, EPL-2.0) için kaynak bağlantıları Streamlit bildirim dosyasındadır."),
    "English": dict(
        title="Licences and Academic Credits",
        intro="This application's own code is GPL-3.0-or-later; the combined distribution is governed by GPL-3.0-only. Earlier MIT grants remain valid. "
              "Third-party components remain under their own licences. The texts below are the repository's original notices.",
        credits="Academic credits", source="Source code", files="Licence and notice files",
        js="Source locations for frontend components sent to your browser (e.g. elkjs 0.12.1, EPL-2.0) are listed in the Streamlit notices file."),
}
SOURCE_URL = "https://github.com/Tatung40/psikoanaliz"
ELKJS_URL = "https://github.com/kieler/elkjs/tree/0.12.1"


def render():
    lang = st.radio("Dil / Language", list(TEXT), horizontal=True, key="licenses_lang")
    t = TEXT[lang]
    st.subheader(t["title"])
    st.markdown(t["intro"])
    st.markdown(f"**{t['source']}:** {SOURCE_URL} · elkjs: {ELKJS_URL}")
    st.caption(t["js"])
    st.markdown("Portions of this software are copyright © 2026 The FreeType Project (www.freetype.org). All rights reserved.")
    with st.expander(t["credits"]):
        st.markdown((ROOT / "COPYRIGHT_NOTICE.md").read_text(encoding="utf-8"))
        st.markdown((ROOT / "REFERENCES.md").read_text(encoding="utf-8"))
    st.markdown(f"**{t['files']}**")
    for rel, name in FILES:
        path = ROOT / rel
        if path.is_file():
            st.download_button(name, path.read_bytes(), name, key=f"licenses_dl_{name}", on_click="ignore")
