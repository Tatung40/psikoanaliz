"""Audit application-owned, no-input navigation copy in both locales.

Names/identifiers and Streamlit's own browser chrome are not application copy.
The existing bilingual browser gate separately tests populated screens, exact
2PL parity, actual downloads and the mobile post-analysis state.
"""
import argparse
import ast
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.audit_i18n import has_turkish, NAMES
from ui.design import ENGLISH
from validation.browser_e2e_polytomous_dif import Server, nav_panel, wait_ready

VIEWPORTS = ((1280, 900), (390, 844))
ROUTE_CONSTRUCTORS = (
    ast.Dict, ast.Constant, ast.Tuple, ast.List, ast.ListComp, ast.comprehension,
    ast.FormattedValue, ast.JoinedStr, ast.Name, ast.Load, ast.Store, ast.BinOp, ast.Add,
)
# Autonyms identify options before a user understands the selected language.
AUTONYMS = {"Türkçe", "English"}
TR_LEAKS = frozenset({"Numerical Solver", "Calculate", "Model Comparison", "Person Parameters",
                      "Test Information Function", "Academic Report", "Reports",
                      "Generalizability Theory", "Active page:"})


def route_catalog():
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    value = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "NAV_GROUPS" for t in n.targets))
    assert all(isinstance(n, ROUTE_CONSTRUCTORS) for n in ast.walk(value)), "Review the navigation schema."
    groups = eval(compile(ast.Expression(value), "<navigation literals>", "eval"), {"__builtins__": {}})
    return groups, sorted({route for entries in groups.values() for _, members in entries for _, route in members})


def foreign_fragments(body, locale):
    lines = {line.strip() for line in body.splitlines()} - AUTONYMS
    if locale == "tr":
        return sorted(lines & TR_LEAKS)
    return sorted(line for line in lines if has_turkish(NAMES.sub("", line)))


def run(out):
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    groups, routes = route_catalog()
    report = {"routes": len(routes), "results": [], "unresolved": []}
    with (out / "server.log").open("w") as log, Server(log) as server, sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        # Streamlit application modules may be reloaded: avoid parallel sessions.
        for locale in ("en", "tr"):
            for width, height in VIEWPORTS:
                context = browser.new_context(viewport={"width": width, "height": height},
                                              is_mobile=width == 390, has_touch=width == 390)
                page = context.new_page()
                for route in routes:
                    try:
                        page.goto(f"http://127.0.0.1:{server.port}/?sayfa={quote(route)}&lang={locale}")
                        prefix = "Active page:" if locale == "en" else "Etkin sayfa:"
                        page.get_by_text(prefix, exact=False).first.wait_for(timeout=30000)
                        wait_ready(page, 30000)
                        errors = page.get_by_test_id("stException").all_text_contents()
                        assert not errors, errors
                        shown = lambda text: ENGLISH[text] if locale == "en" else text
                        assert page.get_by_test_id("stPopover").get_by_text(shown("Oturum"), exact=True).count() == 1
                        body = page.get_by_test_id("stMain").inner_text()
                        panel = nav_panel(page)      # opens the Menu popover on phones
                        for menu in groups:
                            assert panel.get_by_text(shown(menu), exact=True).filter(visible=True).count() >= 1, menu
                        body += "\n" + panel.inner_text()
                        hits = foreign_fragments(body, locale)
                        if hits:
                            report["unresolved"].append({"locale": locale, "width": width, "route": route, "strings": hits})
                        report["results"].append({"locale": locale, "width": width, "route": route, "ok": not hits})
                    except Exception as exc:
                        report["unresolved"].append({"locale": locale, "width": width, "route": route, "error": str(exc)})
                context.close()
        browser.close()
    report["status"] = "PASS" if not report["unresolved"] and len(report["results"]) == len(routes)*4 else "FAIL"
    (out / "REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "routes", "unresolved")} | {"checked":len(report["results"])}, ensure_ascii=False))
    return report["status"] == "PASS"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(0 if run(parser.parse_args().output) else 1)
