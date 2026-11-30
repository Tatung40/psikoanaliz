"""Rendered notes after the box policy (ui.presentation): blocking warnings plus plain-text captions (and any remaining
info/success elements, which the policy no longer produces)."""


def notes(at):
    return list(at.warning) + list(at.caption) + list(at.info) + list(at.success)
