"""Progress messages name the scientific operation in the page language, never the software that carries it out."""
import ast
import contextlib
from pathlib import Path
import re

import pytest

from ui.i18n import PROGRESS, _wrap_spinner, translate

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "app.py", *sorted((ROOT / "pages").glob("*.py")), *sorted((ROOT / "ui").glob("*.py"))]
SOFTWARE = re.compile(r"(?i)python|mirt|raschpy|scipy|lme4|\bTAM\b|\bR\b|gerçek|deneysel|actual|experimental|çalışıyor|running")
INSTALL = re.compile(r"kuruluyor")          # installing a package: its name is the information


def _texts(node):
    if isinstance(node, ast.IfExp):
        return _texts(node.body) + _texts(node.orelse)
    if isinstance(node, ast.JoinedStr):
        return ["".join(v.value if isinstance(v, ast.Constant) else "2PL" for v in node.values)]
    assert isinstance(node, ast.Constant), "progress text must be a literal so that it can be audited"
    return [node.value]


def _messages():
    out = []
    for file in FILES:
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr == "spinner":
                out += [("spinner", t) for t in _texts(node.args[0])]
            elif node.func.attr in ("progress", "status", "toast"):
                out += [("bar", t) for k in node.keywords if k.arg in ("text", "label") for t in _texts(k.value)]
    return out


MESSAGES = _messages()


def _shown(kind, text, locale, monkeypatch):
    if kind == "bar":
        return translate(text, locale)
    seen = []
    monkeypatch.setattr("ui.i18n.current", lambda: locale)
    with _wrap_spinner(lambda value, *a, **k: seen.append(value) or contextlib.nullcontext())(text):
        pass
    return seen[0]


def test_every_indicator_is_covered():
    spinners = {t for kind, t in MESSAGES if kind == "spinner"}
    assert len(MESSAGES) >= 33 and set(PROGRESS) <= spinners      # no rule for a message that no longer exists


@pytest.mark.parametrize("kind,text", sorted(set(MESSAGES)))
def test_message_names_the_operation_in_both_languages(kind, text, monkeypatch):
    turkish, english = (_shown(kind, text, locale, monkeypatch) for locale in ("tr", "en"))
    assert turkish != english and not re.search(r"[çğıöşüÇĞİÖŞÜ]", english)
    assert kind == "bar" or turkish.endswith("…") and english.endswith("…") and "..." not in turkish + english
    if not INSTALL.search(text):
        assert not SOFTWARE.search(turkish) and not SOFTWARE.search(english)
