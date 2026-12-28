"""Current display rules after an in-place redeploy.

The display modules replace Streamlit's element methods once per process. After an in-place redeploy the modules are
imported again (see project_modules), but the replaced methods still belong to the previous version. They look
installed, so the new rules were never applied: removed table columns stayed visible and essential notices, which are
registered in the new module, were dropped. Every page calls release() before the display modules install themselves.
It restores Streamlit's own methods when any replacement comes from a module that is no longer the loaded one.
"""
import sys
import threading
import types

MARKS = ("__plain_heading__", "__i18n__", "__presentation__", "__academic_capture__")
_LOCK = sys.__dict__.setdefault("_psikoanaliz_display_lock", threading.Lock())


def _replaced(method):
    return isinstance(method, (types.FunctionType, types.MethodType)) and any(getattr(method, m, False) for m in MARKS)


def _outdated(method):
    space = method.__globals__
    module = sys.modules.get(space.get("__name__"))
    return module is None or vars(module) is not space


def release():
    """Restore the element methods when a replacement is outdated; return the restored names."""
    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator
    with _LOCK:
        methods = {name: method for name, method in list(vars(DeltaGenerator).items()) if _replaced(method)}
        shortcuts = {name: method for name, method in list(vars(st).items()) if _replaced(method)}
        if not any(map(_outdated, [*methods.values(), *shortcuts.values()])):
            return []
        for name in methods:
            delattr(DeltaGenerator, name)  # the original stays on the Streamlit mixin class
        for name in shortcuts:
            setattr(st, name, getattr(st._main, name))
        return sorted({*methods, *shortcuts})
