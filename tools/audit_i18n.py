"""Complete static TR/EN coverage audit over every user-facing module.

Candidates: every Turkish string constant and every f-string with Turkish text in app.py, pages/, ui/,
reports/ and core/ (messages raised by engines reach the screen).  A candidate is resolved only when the
runtime translator (``ui.i18n``) actually renders it in English, or when it is listed with a reason in
``ui/locales/i18n_exempt.json`` (CSS, regular expressions, identifiers, data-generator literals).
Docstrings, regex/lookup arguments, comparisons and subscripts are internal and never displayed.
"""
import ast, json, pathlib, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ui.i18n import _en  # noqa: E402

TURKISH = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
WORDS = re.compile(r"\b(ve|ile|için|bir|bu|yok|var|değil|olarak|madde|Madde|puan|Puan|grup|Grup|kişi|Kişi|Kestirim|"
                   r"Yöntem|Durum|Değer|Ortalama|Toplam|Analiz|analiz|Sonuç|Uyarı|Not)\b")
INTERNAL_CALLS = {"compile", "search", "match", "sub", "findall", "fullmatch", "split", "startswith", "endswith",
                  "get", "pop", "setdefault", "replace", "__getitem__"}
EXEMPT = json.loads((ROOT / "ui/locales/i18n_exempt.json").read_text(encoding="utf-8"))


def files():
    return [ROOT / "app.py", *sorted((ROOT / "pages").glob("*.py")), *sorted((ROOT / "ui").glob("*.py")),
            *sorted((ROOT / "reports").glob("*.py")), *sorted((ROOT / "core").glob("*.py"))]


def candidates(path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    skip = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body and \
                isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            skip.add(id(body[0].value))
        if isinstance(node, ast.JoinedStr):
            skip.update(id(v) for v in node.values)
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in INTERNAL_CALLS: skip.update(id(a) for a in node.args)
        if isinstance(node, ast.Subscript): skip.add(id(node.slice))
        if isinstance(node, ast.Compare): skip.update(id(c) for c in [node.left, *node.comparators])
    rel = str(path.relative_to(ROOT))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            text = node.value
            if text.strip() and (TURKISH.search(text) or WORDS.search(text)) and not re.search(r"\(\?|\\[bsd]|\[\^", text):
                yield {"path": rel, "line": node.lineno, "source": text}
        elif isinstance(node, ast.JoinedStr):
            parts = [v.value if isinstance(v, ast.Constant) else None for v in node.values]
            if any(p and TURKISH.search(p) for p in parts):
                yield {"path": rel, "line": node.lineno, "dynamic": True, "parts": parts,
                       "source": "".join(p if p is not None else "{…}" for p in parts)}


NAMES = re.compile(r"Aydın|Kişi_|Türkçe|ogrenci|cevap_anahtari|dogru_cevap")


def resolved(item):
    """Translated means the English rendering contains no residual Turkish text (proper names excepted)."""
    text = item["source"]
    if item.get("dynamic"):
        text = "".join(p if p is not None else "7" for p in item["parts"])
    if text in EXEMPT: return "exempt"
    out = _en(text)
    return "translated" if out != text and not TURKISH.search(NAMES.sub("", out)) else None


def audit():
    found = [dict(item, status=resolved(item)) for path in files() for item in candidates(path)]
    unresolved = [x for x in found if x["status"] is None]
    return {"status": "COMPLETE" if not unresolved else "INCOMPLETE",
            "scope": "app.py, pages/, ui/, reports/, core/: all Turkish literals and f-strings outside docstrings/regex/lookups",
            "candidates": len(found), "translated": sum(x["status"] == "translated" for x in found),
            "exempt": sum(x["status"] == "exempt" for x in found), "unresolved": unresolved}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument("--check", action="store_true"); args = parser.parse_args()
    result = audit()
    pathlib.Path("i18n-coverage.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "candidates", "translated", "exempt")} | {"unresolved": len(result["unresolved"])}))
    if args.check and result["status"] != "COMPLETE": raise SystemExit(1)
