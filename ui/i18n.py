"""Explicit presentation-only localization. Canonical values never pass through translation.

Design (no runtime translation API, no model refit on language switch):
* One centralized catalog (``ui/locales/messages.json``): ``{key: {"tr": ..., "en": ...}}``.
  ``fmt.*`` keys are positional templates (``{0}``, ``{1}``) for runtime-composed messages.
* ``install()`` wraps the raw Streamlit element methods *innermost*, before the presentation
  layer and academic capture, so those layers keep observing canonical Turkish text, keys and
  values.  Only what is sent to the browser (and downloaded docx/xlsx/csv text) is localized.
* Widget values stay canonical: options are localized through ``format_func`` only; keyless
  stateful widgets receive a deterministic key derived from their canonical arguments, so the
  widget identity (and therefore state, caches and fitted results) is identical in TR and EN.
* User data (uploaded column names and categorical cell values) is never translated.
"""
import hashlib
from contextlib import contextmanager
from functools import lru_cache
import inspect
import io
import json
import re
from pathlib import Path
from string import Formatter

CATALOG = json.loads((Path(__file__).parent / "locales/messages.json").read_text(encoding="utf-8"))
CATALOG.update(json.loads((Path(__file__).parent / "locales/release.json").read_text(encoding="utf-8")))
LANGUAGE_KEY = "_presentation_locale"
_LANGUAGE_WIDGET_KEY = "_presentation_locale_control"
LANGUAGES = ("tr", "en")
_FLAG = "__i18n__"

# Immutable catalog: retain FIRST key, including duplicate Turkish labels.
_LABEL_KEYS = {}
for _key, _row in CATALOG.items():
    if not _key.startswith("fmt."):
        _LABEL_KEYS.setdefault(_row["tr"], _key)
del _key, _row


def language(state):
    value = state.get(LANGUAGE_KEY, "tr")
    return value if value in LANGUAGES else "tr"


def t(key, locale="tr", **values):
    if locale not in LANGUAGES: raise ValueError("Unsupported presentation locale")
    text = CATALOG[key][locale]
    required = {field for _, field, _, _ in Formatter().parse(text) if field}
    if required != set(values): raise ValueError("Translation placeholder mismatch")
    return text.format(**values)


def label(canonical, locale="tr"):
    """Only call for developer-owned presentation labels, never user-supplied text."""
    if type(canonical) is not str:
        matches = [key for key, row in CATALOG.items() if row["tr"] == canonical and not key.startswith("fmt.")]
        return t(matches[0], locale) if matches else canonical
    key = _LABEL_KEYS.get(canonical)
    return t(key, locale) if key is not None else canonical


def localized_frame(frame, column_keys, locale="tr"):
    """Explicit schema: copy headers only. User columns/cells, IDs and numerical arrays remain intact."""
    mapping = {column: t(key, locale) for column, key in column_keys.items()}
    if not set(mapping) <= set(frame.columns): raise ValueError("Unknown presentation column")
    names = [mapping.get(column, column) for column in frame.columns]
    if len(set(names)) != len(names): raise ValueError("Translated column collision")
    return frame.copy(deep=True).set_axis(names, axis=1)


# ---------------------------------------------------------------- catalog lookup
STATIC = {row["tr"]: row["en"] for key, row in CATALOG.items() if not key.startswith("fmt.") and row["tr"] != row["en"]}
_STRIPPED = {k.strip(): v.strip() for k, v in STATIC.items() if k.strip()}
# The presentation layer reuses markdown section headings as plain expander labels.
_HEADING = re.compile(r"#{1,6}\s+")
for _tr, _english in list(_STRIPPED.items()):
    if _HEADING.match(_tr) and "\n" not in _tr:
        _STRIPPED.setdefault(_HEADING.sub("", _tr, count=1), _HEADING.sub("", _english, count=1))
del _tr, _english

# Presentation wrappers may capitalize canonical labels after source extraction.
# Exact translations take priority; do not guess when folded labels are ambiguous.
def _fold(text):
    return text.casefold().replace("\u0307", "")


def _unambiguous_case_variants(entries):
    variants = {}
    for source, result in entries.items():
        key = _fold(source)
        if key not in variants:
            variants[key] = result
        elif variants[key] is not None and _fold(variants[key]) != _fold(result):
            variants[key] = None
    return {key: result for key, result in variants.items() if result is not None}


_FOLDED = _unambiguous_case_variants(_STRIPPED)
# Only explicitly registered presentation aliases are reversible. Never infer
# canonical values from the complete English catalog (many entries are aliases).
_TO_TURKISH_DISPLAY = {row["en"]: row["tr"] for key, row in CATALOG.items()
                       if key.startswith("display.")}
_PANEL_NUMBER = re.compile(r"^(.+?)( \(\d+\))$", re.S)

# Runtime concatenations ("Etiket: " + value, value + " açıklama"): catalog pieces ending/starting at a non-word boundary
_PREFIX = sorted((k for k in STATIC if len(k.strip()) >= 6 and not k[-1].isalnum()), key=len, reverse=True)
_SUFFIX = sorted((k for k in STATIC if len(k.strip()) >= 6 and not k[0].isalnum()), key=len, reverse=True)


def _template(tr):
    pieces = re.split(r"\{(\d+)\}", tr)
    pattern = "".join(re.escape(p) if i % 2 == 0 else f"(?P<p{p}>.*?)" for i, p in enumerate(pieces))
    return re.compile(pattern + r"\Z", re.S)


TEMPLATES = sorted(((_template(row["tr"]), row["en"], len(re.sub(r"\{\d+\}", "", row["tr"])))
                    for key, row in CATALOG.items() if key.startswith("fmt.")), key=lambda x: -x[2])
TEMPLATES += [(_template(_HEADING.sub("", row["tr"], count=1)), _HEADING.sub("", row["en"], count=1), 0)
              for key, row in CATALOG.items() if key.startswith("fmt.") and _HEADING.match(row["tr"])]
_MD = re.compile(r"^(\s*(?:#{1,6}\s+|[-*+]\s+|>\s*|\d+[.)]\s+)*)(.*?)(\s*)$", re.S)
_WRAP = re.compile(r"^(\*\*|\*|_|`)(.+)\1$", re.S)
_BOLD = re.compile(r"^<b>(.+)</b>$", re.S)  # chart titles
_EDGE = re.compile(r"^([\W_]*)(.*?)([\W_]*)$", re.S)
_SPLIT = re.compile(r"(\s+[|›·—]\s+|(?<=[.!?:;])\s+)")





def protected():
    """Uploaded data labels (column names, categorical values) that must never be translated."""
    try:
        import streamlit as st
        state = st.session_state
        names = ("raw_df", "scored_df", *sorted(str(k) for k in list(state.keys()) if str(k).endswith("_source")))
        token = tuple((n, id(state.get(n))) for n in names) + tuple(repr(state.get(n)) for n in ("item_cols", "group_col", "id_col"))
        cached = state.get("_translation_labels")
        if cached is not None and cached[0] == token:
            return cached[1]
        out = set()
        for name in names:
            frame = state.get(name)
            if hasattr(frame, "columns") and hasattr(frame, "select_dtypes"):
                out.update(map(str, frame.columns))
                for column in frame.select_dtypes(include=["object", "string", "category"]).columns[:500]:
                    out.update(map(str, frame[column].dropna().unique()[:2000]))
        for name in ("item_cols", "group_col", "id_col"):
            value = state.get(name)
            out.update(map(str, value if isinstance(value, (list, tuple)) else [value] if value else []))
        labels = frozenset(out)
        state["_translation_labels"] = (token, labels)
        return labels
    except Exception:
        return frozenset()


@lru_cache(maxsize=8192)
def _entry(text):
    """Translation of a text that is one catalog entry or template as a whole, otherwise None."""
    core = text.strip()
    if core.count("(") != core.count(")"): return None
    hit = _STRIPPED.get(core) or _FOLDED.get(_fold(core))
    if hit is None:
        for pattern, english, _ in TEMPLATES:
            match = pattern.match(core)
            if match:
                hit = english.format(*(_en(v, 1) for _, v in sorted(match.groupdict().items(), key=lambda kv: int(kv[0][1:]))))
                break
    if hit is None and core.endswith(";"):
        hit = _entry(core[:-1])
        if hit is not None: hit += ";"
    return None if hit is None else text[:len(text) - len(text.lstrip())] + hit + text[len(text.rstrip()):]


def _en(text, depth=0):
    if not text.strip() or depth > 4: return text
    hit = STATIC.get(text)
    if hit is not None: return hit
    bold = _BOLD.match(text)
    if bold: return f"<b>{_en(bold.group(1), depth + 1)}</b>"
    core = text.strip()
    if core in _STRIPPED:
        return text[:len(text) - len(text.lstrip())] + _STRIPPED[core] + text[len(text.rstrip()):]
    hit = _FOLDED.get(_fold(core))
    if hit is not None:
        return text[:len(text) - len(text.lstrip())] + hit + text[len(text.rstrip()):]
    # A duplicate report/result panel receives a display-only ordinal suffix.
    numbered = _PANEL_NUMBER.fullmatch(text)
    if numbered:
        title, suffix = numbered.groups()
        out = _en(title, depth + 1)
        if out != title: return out + suffix
    for pattern, english, _ in TEMPLATES:
        match = pattern.match(text)
        if match:
            values = [_en(v, depth + 1) for _, v in sorted(match.groupdict().items(), key=lambda kv: int(kv[0][1:]))]
            return english.format(*values)
    if "\n" in text:
        return "\n".join(_en(line, depth) for line in text.split("\n"))
    lead, body, tail = _MD.match(text).groups()
    if lead or tail:
        out = _en(body, depth + 1)
        if out != body: return lead + out + tail
    wrapped = _WRAP.match(body)
    if wrapped:
        out = _en(wrapped.group(2), depth + 1)
        if out != wrapped.group(2): return lead + wrapped.group(1) + out + wrapped.group(1) + tail
    # Composed paragraphs: an entry can contain ";" or ":" itself, so find the shortest leading part that is an entry.
    pieces = _SPLIT.split(text)
    for k in range(1, len(pieces) - 1, 2):
        head = _entry("".join(pieces[:k]))
        if head is not None: return head + pieces[k] + _en("".join(pieces[k + 1:]), depth)
    for key in _PREFIX:
        if text.startswith(key) and text != key:
            return STATIC[key] + _en(text[len(key):], depth + 1)
    for key in _SUFFIX:
        if text.endswith(key) and text != key:
            return _en(text[:-len(key)], depth + 1) + STATIC[key]
    edge = _EDGE.match(text)
    if edge and (edge.group(1) or edge.group(3)) and edge.group(2):
        out = _en(edge.group(2), depth + 1)
        if out != edge.group(2): return edge.group(1) + out + edge.group(3)
    parts = _SPLIT.split(text, maxsplit=1)
    if len(parts) == 3:  # head + separator + tail; the tail is first tried as a whole sentence group
        out = _en(parts[0], depth + 1) + parts[1] + _en(parts[2], depth)
        if out != text: return out
    return text


def translate(text, locale=None, keep=frozenset()):
    """Display string for the active locale; non-strings and protected user labels are returned unchanged."""
    if locale is None: locale = current()
    if not isinstance(text, str) or text in keep: return text
    return _TO_TURKISH_DISPLAY.get(text, text) if locale == "tr" else _en(text)


def current():
    try:
        import streamlit as st
        return language(st.session_state)
    except Exception:
        return "tr"


# ---------------------------------------------------------------- display objects (always copies)
def frame(data, locale=None, keep=None, *, preserve_columns=False):
    import pandas as pd
    if locale is None: locale = current()
    keep = protected() if keep is None else keep
    if type(data).__name__ == "Styler":
        from copy import deepcopy
        shown = deepcopy(data)
        shown.data = frame(data.data, locale, keep, preserve_columns=preserve_columns)
        shown.index, shown.columns = shown.data.index, shown.data.columns
        return shown
    if not isinstance(data, (pd.DataFrame, pd.Series)): return data
    tr = lambda v: translate(v, locale, keep)
    out = data.copy(deep=True)
    if isinstance(out, pd.Series):
        if not preserve_columns: out.name = tr(out.name)
        if pd.api.types.is_string_dtype(out.dtype): out = out.map(tr, na_action="ignore")
        out.index = out.index.map(tr) if pd.api.types.is_string_dtype(out.index.dtype) else out.index
        return out
    columns = [tr(c) if isinstance(c, str) else c for c in out.columns]
    if not preserve_columns and len(set(map(str, columns))) == len(columns): out.columns = columns
    for i in range(out.shape[1]):
        if pd.api.types.is_string_dtype(out.iloc[:, i].dtype) and str(data.columns[i]) not in keep:
            out.isetitem(i, out.iloc[:, i].map(tr, na_action="ignore"))
    if pd.api.types.is_string_dtype(out.index.dtype) and not out.index.has_duplicates:
        index = out.index.map(tr)
        if not index.has_duplicates: out.index = index
    return out


def figure(fig, locale=None, keep=None):
    """Plotly: translated copy of titles, axis/legend labels, annotations and trace names."""
    if locale is None: locale = current()
    if locale == "tr" or fig is None: return fig
    try:
        import plotly.graph_objects as go
        spec = (fig if isinstance(fig, dict) else go.Figure(fig).to_dict())
    except Exception:
        return fig
    keep = protected() if keep is None else keep
    tr = lambda v: translate(v, locale, keep)

    def walk(node, parent=""):
        if isinstance(node, dict) and {"dtype", "bdata"} <= set(node):   # plotly 6 encodes arrays; static export needs the numbers
            import base64
            import numpy as np
            values = np.frombuffer(base64.b64decode(node["bdata"]), dtype=node["dtype"])
            shape = node.get("shape")
            return values if shape is None else values.reshape([int(n) for n in (shape.split(",") if isinstance(shape, str) else np.atleast_1d(shape))])
        if isinstance(node, dict):
            return {k: (tr(v) if isinstance(v, str) and k in ("text", "name", "title", "hovertemplate", "legendgrouptitle")
                        else [tr(x) for x in v] if k in ("ticktext", "x", "y", "labels") and isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v)
                        else walk(v, k)) for k, v in node.items()}
        if isinstance(node, list): return [walk(v, parent) for v in node]
        return node
    try:
        return go.Figure(walk(spec))
    except Exception:
        return fig


def export_bytes(data, file_name="", mime="", locale=None):
    """Localize text of docx/xlsx/csv downloads; numbers, ZIP/py/json provenance packages stay byte-identical."""
    if locale is None: locale = current()
    name = str(file_name or "").lower()
    if (not isinstance(data, (bytes, bytearray, str)) or not name.endswith((".docx", ".xlsx", ".csv"))
            or (locale == "tr" and not name.endswith(".docx"))):
        return data
    keep = protected()
    tr = lambda v: translate(v, locale, keep)
    try:
        if name.endswith(".csv"):
            import csv
            text = data.decode("utf-8-sig") if isinstance(data, (bytes, bytearray)) else data
            bom = isinstance(data, (bytes, bytearray)) and bytes(data).startswith(b"\xef\xbb\xbf")
            # Masked IRT covariance files use pandas' comma dialect. A 4096-byte
            # sample can end mid-row before Sniffer sees enough complete rows.
            if name.endswith("ortak_kovaryans.csv"):
                dialect = csv.excel
            else:
                dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t") if text.strip() else csv.excel
            rows = [[tr(cell) for cell in row] for row in csv.reader(io.StringIO(text), dialect)]
            out = io.StringIO(); csv.writer(out, dialect, lineterminator="\n" if "\r\n" not in text else "\r\n").writerows(rows)
            result = out.getvalue()
            return ((b"\xef\xbb\xbf" if bom else b"") + result.encode("utf-8")) if isinstance(data, (bytes, bytearray)) else result
        if name.endswith(".xlsx"):
            import openpyxl
            book = openpyxl.load_workbook(io.BytesIO(bytes(data)))
            # Sheet names and table headers can be referenced by workbook
            # formulas or Excel structured references. Leave those bytes intact.
            if any(cell.data_type == "f" for sheet in book.worksheets
                   for row in sheet.iter_rows() for cell in row):
                return data
            for sheet in book.worksheets:
                sheet.title = tr(sheet.title)[:31] if tr(sheet.title)[:31] not in book.sheetnames else sheet.title
                for row in sheet.iter_rows():
                    for cell in row:
                        if isinstance(cell.value, str) and not cell.value.startswith("="): cell.value = tr(cell.value)
            out = io.BytesIO(); book.save(out); return out.getvalue()
        import docx
        document = docx.Document(io.BytesIO(bytes(data)))

        def paragraphs(container):
            yield from container.paragraphs
            for table in getattr(container, "tables", []):
                for row in table.rows:
                    for cell in row.cells: yield from paragraphs(cell)
        sections = [document] + [part for s in document.sections for part in (s.header, s.footer)]
        changed = False
        for container in sections:
            for paragraph in paragraphs(container):
                text = paragraph.text; new = tr(text)
                if new != text and paragraph.runs:
                    changed = True
                    paragraph.runs[0].text = new
                    for run in paragraph.runs[1:]: run.text = ""
        title = document.core_properties.title or ""
        new_title = tr(title)
        if not changed and new_title == title:
            return data
        document.core_properties.title = new_title
        out = io.BytesIO(); document.save(out); return out.getvalue()
    except Exception:
        return data


# ---------------------------------------------------------------- Streamlit wiring
STATEFUL = {"selectbox", "multiselect", "radio", "checkbox", "toggle", "slider", "select_slider", "number_input",
            "text_input", "text_area", "date_input", "time_input", "file_uploader", "color_picker",
            "segmented_control", "pills", "feedback"}
CHOICE = {"selectbox", "multiselect", "radio", "select_slider", "segmented_control", "pills"}
# These pinned DIF views expose machine IDs directly. Alias only their keyed
# selectboxes, never the same strings in data, unrelated controls or exports.
_SELECTBOX_CAPTIONS = {
    "dc_correction": {"none": "Düzeltme yok"},
    "dc_lr_test": {"omnibus": "Omnibus", "uniform": "Tekdüze", "nonuniform": "Tekdüze olmayan"},
    "dc_sib_method": {"original": "Özgün", "crossing": "Kesişen"},
    "pmd_correction": {"fdr_bh": "Benjamini–Hochberg (BH)", "holm": "Holm",
                       "bonferroni": "Bonferroni", "none": "Düzeltme yok"},
}
# These titles are developer copy even when a group value uses the same text.
_DIF_GROUP_LABELS = {"dc_ref": "Referans", "dc_focal": "Odak", "b34_ref": "Referans", "b34_foc": "Odak"}
TEXT_ARGS = {"markdown": "body", "caption": "body", "title": "body", "header": "body", "subheader": "body",
             "text": "body", "info": "body", "warning": "body", "error": "body", "success": "body",
             "button": "label", "download_button": "label", "form_submit_button": "label", "expander": "label",
             "popover": "label", "metric": "label", "link_button": "label", "page_link": "label",
             "progress": "text", "toast": "body", "status": "label"}
FRAMES = {"dataframe": "data", "table": "data", "bar_chart": "data", "line_chart": "data",
          "area_chart": "data", "scatter_chart": "data"}
FIELDS = ("label", "help", "placeholder", "caption", "text", "body", "title", "x_label", "y_label")


def _stable_key(name, bound):
    """Same identity Streamlit derives for an unkeyed widget, computed on canonical arguments only."""
    parts = []
    for k, v in sorted(bound.items()):
        if k in ("self", "key", "on_change", "args", "kwargs", "format_func", "label_visibility", "disabled") or callable(v):
            continue
        if k == "options":
            ff = bound.get("format_func") or str
            try: v = [str(ff(o)) for o in v]
            except Exception: v = repr(v)
        if hasattr(v, "to_dict"): v = repr(v)
        parts.append((k, repr(v)))
    return "_i18n_" + name + "_" + hashlib.sha256(repr(parts).encode()).hexdigest()[:20]



def _choice_canonicalizer(options, formatter, keep):
    """Recover canonical option values from either locale's serialized labels.

    Streamlit may deserialize an obsolete formatted label as a new raw string.
    Resolve only unambiguous developer-rendered labels; never translate IDs/data.
    """
    options = tuple(options)
    aliases = {}
    canonical_strings = {o for o in options if isinstance(o, str)}
    for option in options:
        shown = str(formatter(option))
        for text in (shown, translate(shown, "tr", keep), translate(shown, "en", keep)):
            aliases.setdefault(text, []).append(option)
    def one(value):
        if not isinstance(value, str) or value in canonical_strings:
            return value
        matches = aliases.get(value, ())
        if not matches:
            return value  # preserve supported user-created options
        first = matches[0]
        if any(v is not first and v != first for v in matches[1:]):
            raise ValueError("Ambiguous localized choice")
        return first
    return lambda value: [one(v) for v in value] if isinstance(value, list) else one(value)


def _wrap(raw, name):
    signature = inspect.signature(raw)

    def call(*args, **kwargs):
        try:
            bound = signature.bind_partial(*args, **kwargs).arguments
        except TypeError:
            return raw(*args, **kwargs)
        values = dict(bound)
        if name in STATEFUL and values.get("key") is None and "key" in signature.parameters:
            values["key"] = _stable_key(name, values)     # identical in TR and EN: state survives switching
        locale = current()
        canonicalize = None
        formatter = values.get("format_func") or str
        if name in CHOICE and "options" in values:
            # Snapshot the canonical formatter, before presentation localization.
            options = () if values["options"] is None else tuple(values["options"])
            values["options"] = options
            key = values.get("key")
            captions = _SELECTBOX_CAPTIONS.get(key) if name == "selectbox" else None
            if captions:
                def localized_caption(option, base=formatter):
                    return captions[option] if option in captions else base(option)
                formatter = localized_caption
            canonicalize = _choice_canonicalizer(options, formatter, protected())
            callback = values.get("on_change")
            if key is not None and "on_change" in signature.parameters and callback != "ignore":
                def changed(*a, _key=key, _callback=callback, _canonicalize=canonicalize, **k):
                    import streamlit as st
                    if _key in st.session_state:
                        st.session_state[_key] = _canonicalize(st.session_state[_key])
                    if callable(_callback):
                        return _callback(*a, **k)
                values["on_change"] = changed
        self_ = values.pop("self", None)
        if locale in LANGUAGES:
            keep = protected()
            tr = lambda v: translate(v, locale, keep)
            if name in CHOICE and "options" in signature.parameters:
                values["format_func"] = lambda option, _f=formatter: tr(_f(option))
            if name == "tabs" and values.get("tabs") is not None:
                values["tabs"] = [tr(x) for x in values["tabs"]]
                if isinstance(values.get("default"), str): values["default"] = tr(values["default"])
            if isinstance(values.get("captions"), (list, tuple)):
                values["captions"] = [tr(x) for x in values["captions"]]
            if name in TEXT_ARGS and isinstance(values.get(TEXT_ARGS[name]), str):
                values[TEXT_ARGS[name]] = tr(values[TEXT_ARGS[name]])
            for field in FIELDS:
                if field in values and isinstance(values[field], str):
                    if (name == "selectbox" and field == "label"
                            and _DIF_GROUP_LABELS.get(values.get("key")) == values[field]):
                        values[field] = translate(values[field], locale)
                    else:
                        values[field] = tr(values[field])
            if name in FRAMES and values.get(FRAMES[name]) is not None:
                data = values[FRAMES[name]]
                keep_schema = name == "dataframe" and "column_config" in signature.parameters
                values[FRAMES[name]] = frame(data, locale, keep, preserve_columns=keep_schema)
                config = values.get("column_config")
                def localized_config(value):
                    if not isinstance(value, dict): return tr(value)
                    return {**value, **{field: tr(value[field]) for field in ("label", "help", "placeholder")
                                        if field in value}}
                if keep_schema:
                    # Column labels belong to the frontend. Arrow field names,
                    # column order, callbacks and established scientific schemas do not.
                    config = {key: localized_config(value) for key, value in (config or {}).items()}
                    table = data.data if type(data).__name__ == "Styler" else data
                    columns = getattr(table, "columns", None)
                    if columns is None and type(table).__name__ == "Series":
                        columns = (table.name,)
                    for column in (() if columns is None else columns):
                        if not isinstance(column, str) or tr(column) == column:
                            continue
                        if column not in config:
                            config[column] = tr(column)
                        elif isinstance(config[column], dict) and not config[column].get("label"):
                            config[column] = {**config[column], "label": tr(column)}
                    if config: values["column_config"] = config
                else:
                    if isinstance(config, dict):
                        values["column_config"] = {tr(k): localized_config(v) for k, v in config.items()}
                    for listed in ("column_order", "x", "y"):
                        if isinstance(values.get(listed), (list, tuple)):
                            values[listed] = [tr(c) for c in values[listed]]
                        elif isinstance(values.get(listed), str):
                            values[listed] = tr(values[listed])
            if name == "plotly_chart":
                values["figure_or_data"] = figure(values.get("figure_or_data"), locale, keep)
            if name == "download_button":
                key = str(values.get("key") or "")
                fname = str(values.get("file_name") or "")
                if not key.startswith(("repro_", "raw_", "examples_")) and fname != "psikoanaliz_kayip_veri_islenmis.csv":
                    values["data"] = export_bytes(values.get("data"), fname, values.get("mime"), locale)
            if name == "pyplot":
                return _pyplot(raw, self_, values, tr)
        lead = [self_] if self_ is not None else []
        result = raw(*lead, **values)
        return canonicalize(result) if canonicalize is not None else result
    call.__signature__ = signature
    call.__name__ = getattr(raw, "__name__", name); call.__doc__ = raw.__doc__
    setattr(call, _FLAG, True)
    return call


@contextmanager
def matplotlib_text(fig, translate_text=None):
    """Localize rendering, restoring the same plot and artist text afterwards."""
    import matplotlib.text
    tr = translate_text or (lambda value: translate(value, keep=protected()))
    saved = []
    try:
        for item in fig.findobj(matplotlib.text.Text):
            text = item.get_text()
            new = tr(text)
            if new != text:
                saved.append((item, text))
                item.set_text(new)
        yield
    finally:
        for item, text in saved:
            item.set_text(text)


def _pyplot(raw, self_, values, tr):
    fig = values.get("fig")
    if fig is None:
        import matplotlib.pyplot as plt
        fig = plt.gcf()
    with matplotlib_text(fig, tr):
        values["fig"] = fig
        return raw(*([self_] if self_ is not None else []), **values)


# What a progress message shows: the scientific operation, not the software or solver that carries it out. Views keep their
# text; engine names and versions stay in the results, reports and reproducibility records.
_MODEL = "Model parametreleri kestiriliyor…"
_GROUPS = "Çok gruplu modellerin parametreleri kestiriliyor…"
PROGRESS = {
    "Python mirt kestirimi çalışıyor": _MODEL,
    "Deneysel Python mirt kestirimi hesaplanıyor…": _MODEL,
    "Gerçek Python mirt marjinal ML kestirimi": _MODEL,
    "Deneysel SciPy genel CFA marjinal ML kestirimi": _MODEL,
    "RaschPy kestirimi...": _MODEL,
    "Çok kategorili model kalibre ediliyor": _MODEL,
    "Rasch modeli kestiriliyor (MML)…": _MODEL,
    "RSM kestiriliyor…": _MODEL,
    "Gerçek Python mirt çok gruplu ML kestirimi": _GROUPS,
    "GRM ortak çok gruplu modelleri kestiriliyor": _GROUPS,
    "Kişi puanları hesaplanıyor": "Birey yetenek düzeyleri kestiriliyor…",
    "G/D çalışmaları hesaplanıyor…": "Varyans bileşenleri kestiriliyor…",
    "DIF hesaplanıyor…": "DIF istatistikleri hesaplanıyor…",
    "Bootstrap yeniden kestirimleri...": "Standart hatalar bootstrap ile kestiriliyor…",
    "Hesaplanıyor...": "Özdeğerler ve faktör yükleri hesaplanıyor…",
    "Kestirim ve tanılar hesaplanıyor...": "Model parametreleri, yerel bağımsızlık ve madde uyumu hesaplanıyor…",
    "Ek grafikler...": "Ek grafikler hazırlanıyor…",
    "Hazırlanıyor...": "Dışa aktarma dosyaları hazırlanıyor…",
}


def _wrap_spinner(raw):
    def spinner(text="In progress...", *args, **kwargs):
        return raw(translate(PROGRESS.get(text, text)).rstrip(".… ") + "…", *args, **kwargs)
    spinner.__signature__ = inspect.signature(raw); setattr(spinner, _FLAG, True)
    return spinner


NAMES = (set(TEXT_ARGS) | set(FRAMES) | STATEFUL | {"tabs", "plotly_chart", "pyplot"})


def install():
    """Idempotent and innermost: must run before ui.presentation / ui.academic_word wrap the same methods."""
    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator
    for name in sorted(NAMES):
        raw = getattr(DeltaGenerator, name, None)
        if raw is None or getattr(raw, _FLAG, False): continue
        setattr(DeltaGenerator, name, _wrap(raw, name))
        shortcut = getattr(st, name, None)
        if getattr(shortcut, "__self__", None) is st._main and getattr(shortcut, "__func__", None) is raw:
            setattr(st, name, getattr(st._main, name))
    if not getattr(st.spinner, _FLAG, False):
        st.spinner = _wrap_spinner(st.spinner)


def render_language_selector(st):
    if LANGUAGE_KEY not in st.session_state:
        candidate = st.query_params.get("lang", "tr")
        st.session_state[LANGUAGE_KEY] = candidate if candidate in LANGUAGES else "tr"

    # Streamlit removes a widget's state when navigating to another page.
    # Keep the canonical language independent of the radio's widget lifecycle.
    if _LANGUAGE_WIDGET_KEY not in st.session_state:
        st.session_state[_LANGUAGE_WIDGET_KEY] = language(st.session_state)

    def changed():
        st.session_state[LANGUAGE_KEY] = st.session_state[_LANGUAGE_WIDGET_KEY]
        st.query_params["lang"] = language(st.session_state)
    st.radio(t("language"), LANGUAGES, key=_LANGUAGE_WIDGET_KEY, horizontal=True,
             format_func=lambda v: {"tr": "Türkçe", "en": "English"}[v], on_change=changed)
    return language(st.session_state)
