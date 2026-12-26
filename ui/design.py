"""Presentation only: page chrome, navigation and home screen. No estimation, data or report content.

Copy lives in ``ui/locales/design.json``. It is separate from the main catalog because the replay bundles embed
``ui/i18n.py`` and its catalogs, and those files must not change with the look of the interface.
"""
import html
import json
from pathlib import Path

import streamlit as st

from ui.i18n import language, translate

HERE = Path(__file__).parent
COPY = json.loads((HERE / "locales/design.json").read_text(encoding="utf-8"))
ENGLISH = {row["tr"]: row["en"] for row in COPY.values()}


def tx(text):
    """Interface copy in the selected language; labels of the main catalog keep their own translation."""
    if language(st.session_state) == "tr":
        return text
    return ENGLISH.get(text) or translate(text, "en")


def copy(key):
    return tx(COPY[key]["tr"])


def inject_css():
    st.html("<style>" + (HERE / "design.css").read_text(encoding="utf-8") + "</style>")


def brand():
    st.html(f'<div class="ep-brand"><strong>EserPsychometrics</strong><span>{html.escape(copy("brand.sub"))}</span></div>')


def standalone_page():
    """Same look and a way back for the separate missing-data page."""
    inject_css()
    with st.sidebar:
        brand()
    try:
        st.page_link("app.py", label=copy("nav.back"), icon=":material/arrow_back:")
    except (KeyError, st.errors.StreamlitAPIException):
        pass   # the page runs on its own (tests): there is no main page to link to


def breadcrumb(parts):
    trail = " › ".join(html.escape(tx(p)) for p in parts[:-1])
    st.html(f'<div class="ep-crumb">{html.escape(copy("nav.active"))} {trail + " › " if trail else ""}<b>{html.escape(tx(parts[-1]))}</b></div>')


def hero():
    st.html(f'<section class="ep-hero"><div><h1>{html.escape(copy("home.title"))}</h1><p>{html.escape(copy("home.lead"))}</p>'
            f'<p class="ep-author">{html.escape(copy("home.author"))}</p></div></section>')


def _data_status(state):
    frame = state.get("scored_df") if state.get("scored_df") is not None else state.get("raw_df")
    if frame is None:
        st.html(f'<p class="ep-crumb">{html.escape(copy("home.none"))}</p>')
        return
    kind = ("home.unscored" if state.get("scored_df") is None else
            "home.binary" if state.get("is_dichotomous") else "home.poly")
    rows = (("home.persons", len(frame)), ("home.items", len(state.get("item_cols") or ())), ("home.type", copy(kind)))
    st.html('<dl class="ep-status">' + "".join(
        f"<div><dt>{html.escape(copy(k))}</dt><dd>{html.escape(str(v))}</dd></div>" for k, v in rows) + "</dl>")


# Home cards: navigation section and the copy that describes it.
CARDS = ("ctt", "irt", "dif", "mirt", "equating", "gt", "raters", "reports")


def home(groups, navigate):
    """State of the active data and one card per analysis section."""
    loaded = st.session_state.get("raw_df") is not None
    with st.container(border=True, key="ep_data"):
        st.subheader(copy("home.data"))
        _data_status(st.session_state)
        with st.container(horizontal=True, gap="small"):
            st.button(copy("home.upload"), key="home_upload", type="secondary" if loaded else "primary",
                      icon=":material/upload_file:", on_click=navigate, args=("2. Veri Yükleme",))
            if loaded:
                st.button(copy("home.prepare"), key="home_prepare", type="primary", on_click=navigate,
                          args=("3. Puanlama & Veri Hazırlama",))
            st.button(copy("home.guide"), key="home_guide", on_click=navigate, args=("12. Kullanım Kılavuzu",))
    st.subheader(copy("home.analyses"))
    for start in range(0, len(CARDS), 2):
        for column, card in zip(st.columns(2), CARDS[start:start + 2]):
            section = COPY["nav." + card]["tr"]
            with column.container(border=True, key="ep_card_" + card):
                st.html(f'<div class="ep-card"><h4>{html.escape(tx(section))}</h4><p>{html.escape(copy("home." + card))}</p></div>')
                st.button(copy("home.open"), key="home_open_" + card, icon=":material/arrow_forward:", icon_position="right",
                          help=tx(section), on_click=navigate, args=(groups[section][0][1][0][1],))
    st.html(f'<p class="ep-note">{html.escape(copy("home.scope"))}</p>')
