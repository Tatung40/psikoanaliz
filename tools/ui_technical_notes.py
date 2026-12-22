"""Generate docs/UI_TECHNICAL_NOTES.md: every technical note that ui.presentation keeps off the user-facing screens.

Usage: python tools/ui_technical_notes.py [--check]
The text is collected from the literal messages in app.py and ui/*.py, so the documentation stays complete and in
sync with the sources (no duplication: each removed sentence is listed once, under its module).
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ui.presentation import TECH_EXPANDERS, _sentences, clean  # noqa: E402

OUT = ROOT / "docs" / "UI_TECHNICAL_NOTES.md"
KINDS = {"info", "success", "warning", "caption", "markdown", "expander"}
HEAD = """# Arayüz dışı teknik notlar (otomatik)

Bu belge `tools/ui_technical_notes.py` ile kaynak koddan üretilir. Kullanıcı ekranlarında gösterilmeyen
sertifikasyon anlatıları, doğrulama kapsamı, motor/çözücü/tolerans ayrıntıları, çıktı kapatma gerekçeleri ve
yöntemsel notlar burada modül bazında, değiştirilmeden listelenir. Bilimsel kapılar, kanıt dosyaları ve sertifika
matrisleri değişmemiştir; ayrıntılar için:

- Bilimsel sertifikasyon politikası: `validation/SCIENTIFIC_CERTIFICATION_POLICY.md`
- Modül sertifika defterleri: `validation/*/CERTIFICATION.md`, `validation/*CERTIFICATION_MATRIX.md`, `docs/*_VALIDATION.md`
- Eşitleme kapsamı: `core/equating_scope.py` ve `validation/equating/CERTIFICATION.md`
- Kapsam, sınırlılık ve köken bilgisi ayrıca teknik dışa aktarımlarda (DOCX/XLSX/manifest/ZIP) korunur.

Kullanıcı kılavuzu uygulamada: Raporlar → Kullanım Kılavuzu; formüller: Raporlar → Formüller ve Yöntemler.
"""


def _text(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{…}" for v in node.values)
    if isinstance(node, ast.BinOp):
        a, b = _text(node.left), _text(node.right)
        return (a or "") + (b or "") if (a or b) else None
    return None


def removed(text, kind):
    if kind == "expander":
        return [text] if TECH_EXPANDERS.search(text) else []
    out, _ = clean(text, kind)
    if out is None:
        return [text.strip()] if text.strip(" .:") else []
    if kind == "markdown":
        return []
    return [s for s in _sentences(text) if clean(s, kind)[0] is None and s.strip(" .;:")]


def build():
    parts = [HEAD]
    for f in [ROOT / "app.py"] + sorted((ROOT / "ui").glob("*.py")):
        if f.name in ("presentation.py",):
            continue
        notes = []
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in KINDS and node.args:
                t = _text(node.args[0])
                if t:
                    notes += [(node.lineno, s) for s in removed(t, node.func.attr)]
        if notes:
            parts.append(f"\n## {f.relative_to(ROOT).as_posix()}\n")
            seen = set()
            for _, s in sorted(notes):
                if s not in seen:
                    seen.add(s)
                    parts.append("- " + " ".join(s.split()))
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    text = build()
    if "--check" in sys.argv:
        sys.exit(0 if OUT.read_text(encoding="utf-8") == text else "docs/UI_TECHNICAL_NOTES.md is stale")
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT, text.count("\n- "))
