"""Explicit presentation-only localization. Canonical values never pass through translation."""
import json
from pathlib import Path
from string import Formatter

CATALOG=json.loads((Path(__file__).parent/"locales/messages.json").read_text(encoding="utf-8"))
LANGUAGE_KEY="_presentation_locale"
LANGUAGES=("tr","en")

def language(state):
    value=state.get(LANGUAGE_KEY,"tr")
    return value if value in LANGUAGES else "tr"

def t(key,locale="tr",**values):
    if locale not in LANGUAGES: raise ValueError("Unsupported presentation locale")
    text=CATALOG[key][locale]
    required={field for _,field,_,_ in Formatter().parse(text) if field}
    if required!=set(values): raise ValueError("Translation placeholder mismatch")
    return text.format(**values)

def label(canonical,locale="tr"):
    """Only call for developer-owned presentation labels, never user-supplied text."""
    matches=[key for key,row in CATALOG.items() if row["tr"]==canonical]
    return t(matches[0],locale) if matches else canonical

def localized_frame(frame,column_keys,locale="tr"):
    """Explicit schema: copy headers only. User columns/cells, IDs and numerical arrays remain intact."""
    mapping={column:t(key,locale) for column,key in column_keys.items()}
    if not set(mapping)<=set(frame.columns): raise ValueError("Unknown presentation column")
    names=[mapping.get(column,column) for column in frame.columns]
    if len(set(names))!=len(names): raise ValueError("Translated column collision")
    return frame.copy(deep=True).set_axis(names,axis=1)

def render_language_selector(st):
    if LANGUAGE_KEY not in st.session_state:
        candidate=st.query_params.get("lang","tr")
        st.session_state[LANGUAGE_KEY]=candidate if candidate in LANGUAGES else "tr"
    def changed():
        st.query_params["lang"]=language(st.session_state)
    st.radio(t("language"),LANGUAGES,key=LANGUAGE_KEY,horizontal=True,
             format_func=lambda v:{"tr":"Türkçe","en":"English"}[v],on_change=changed)
    return language(st.session_state)
