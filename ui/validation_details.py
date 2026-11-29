"""Compatibility shim: page notices are now handled globally by ui.presentation (no technical expander)."""
from ui.presentation import install


def begin(page=None):
    install()


def end():
    return None
