"""Rendered notes after the box policy (ui.presentation): blocking warnings plus plain-text captions (and any remaining
info/success elements, which the policy no longer produces)."""


def notes(at):
    return list(at.warning) + list(at.caption) + list(at.info) + list(at.success)


def has_scripts(at):
    return any(b.key == "repro_scripts" for b in at.button)


def scripts(at):
    """Open the shared "Analiz Betikleri" dialog (closed by default) and return the code blocks it shows."""
    if not has_scripts(at):
        return []
    at.button(key="repro_scripts").click().run()
    return [c.value for c in at.code]
