"""Drop decorative pictographs from displayed headings, expander and download labels (presentation only).

Loaded before the ``ui`` package, whose import installs localization. The cleaner therefore sits innermost: report
capture, exports and replay bundles keep the recorded text, and only the screen changes. Action buttons and tabs keep
their labels, because browser checks identify them by name.
"""
import re
from functools import wraps

# Status marks (warning, check, cross, coloured circles) carry meaning and are never removed.
_DECORATION = re.compile("^(\\s*(?:#{1,6}\\s+)?)(?:[\U0001F300-\U0001F533\U0001F536-\U0001F7DF\U0001F900-\U0001FAFF"
                         "\u2696\u2699\u25B6\u2B07][\uFE0F\u200D]*)+\\s*")


def plain(text):
    return _DECORATION.sub(r"\1", text) if isinstance(text, str) else text


def _wrap(fn, markdown):
    @wraps(fn)
    def call(self, body="", *args, **kwargs):
        if not markdown or (isinstance(body, str) and body.lstrip().startswith("#")):
            body = plain(body)
        return fn(self, body, *args, **kwargs)
    call.__plain_heading__ = True
    return call


def _wrap_label(fn):
    @wraps(fn)
    def call(self, label, *args, **kwargs):
        return fn(self, plain(label), *args, **kwargs)
    call.__plain_heading__ = True
    return call


def install():
    """Idempotent. Without effect when localization is already installed (module imported on its own in tests)."""
    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator
    for name in ("title", "header", "subheader", "markdown", "expander", "download_button"):
        raw = getattr(DeltaGenerator, name)
        if getattr(raw, "__i18n__", False) or getattr(raw, "__plain_heading__", False):
            continue
        setattr(DeltaGenerator, name, _wrap_label(raw) if name in ("expander", "download_button") else _wrap(raw, name == "markdown"))
        if getattr(getattr(st, name), "__func__", None) is raw:
            setattr(st, name, getattr(st._main, name))
