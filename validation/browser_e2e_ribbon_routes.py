"""Real-Chromium audit of the top-ribbon navigation (all routes, seven viewport widths).

Checks: every ribbon route is reachable and renders without an exception; the dropdown closes after
navigation; no horizontal page overflow; data survive navigation; analysis settings (sidebar) stay
reachable on a phone; privacy clearing works. Screenshots are written for desktop and mobile.
"""
import argparse, json, os, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation.browser_e2e_polytomous_dif import ROOT, Server, ribbon_menus, upload, nav, wait_idle

WIDTHS = tuple(int(w) for w in os.environ.get("RIBBON_WIDTHS", "").split(",") if w) or (320, 375, 390, 430, 768, 1024, 1440)
FULL = (1440, 390)
SKIP = {"🗑️ Oturum Verilerini Temizle"}


def overflow(page):
    return page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")


def open_count(page):
    b = page.locator('[data-testid="stPopoverBody"]')
    return sum(b.nth(i).is_visible() for i in range(b.count()))


def menu_routes(page, menu):
    page.get_by_role("button", name=menu, exact=True).click()
    body = page.locator('[data-testid="stPopoverBody"]').filter(has=page.locator("button")).last
    body.wait_for(state="visible", timeout=10_000)
    labels = [t.strip() for t in body.get_by_role("button").all_inner_texts()]
    page.keyboard.press("Escape"); page.wait_for_timeout(200)
    return [l for l in labels if l and l not in SKIP]


def main(out):
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    res = dict(status="FAIL", widths={}, routes={}, checks={})
    exe = os.environ.get("CHROME_PATH")
    try:
        with open(out / "server.log", "w") as log, Server(log) as srv, sync_playwright() as p:
            browser = p.chromium.launch(**({"executable_path": exe, "args": ["--no-sandbox"]} if exe else {}))
            for w in WIDTHS:
                mobile = w < 768
                page = browser.new_page(viewport=dict(width=w, height=900), is_mobile=mobile, has_touch=mobile)
                page.goto(f"http://127.0.0.1:{srv.port}"); wait_idle(page)
                rec = dict(menus={}, overflow_home=overflow(page), failures=[])
                for menu in ribbon_menus():
                    routes = menu_routes(page, menu); rec["menus"][menu] = len(routes)
                    for label in (routes if w in FULL else routes[:1]):
                        if label in res["routes"].get(w, {}):
                            continue
                        nav(page, label)
                        page.wait_for_timeout(400)
                        errs = page.locator('[data-testid="stException"]').count()
                        ok = dict(page=page.url.split("sayfa=")[-1], exception=errs,
                                  active_label=page.get_by_text("Etkin sayfa:", exact=False).count() == 1, popover_open=open_count(page), overflow=overflow(page))
                        res["routes"].setdefault(w, {})[label] = ok
                        if errs or ok["popover_open"] or ok["overflow"] > 1 or not ok["active_label"]:
                            rec["failures"].append({label: ok})
                        group = page.locator('[data-testid="stButtonGroup"]')
                        if w in FULL and group.count():          # every method in the family selector is a reachable route
                            for opt in group.first.locator("button").all_inner_texts()[1:]:
                                group.first.get_by_text(opt.strip(), exact=True).click(); page.wait_for_timeout(600); wait_idle(page)
                                sub = dict(exception=page.locator('[data-testid="stException"]').count(), overflow=overflow(page))
                                res["routes"].setdefault(w, {})[f"{label} › {opt.strip()}"] = sub
                                if sub["exception"] or sub["overflow"] > 1:
                                    rec["failures"].append({f"{label} › {opt.strip()}": sub})
                                group = page.locator('[data-testid="stButtonGroup"]')
                if w in (1440, 390):
                    nav(page, "İki Kategorili Modeller › 2PL"); page.screenshot(path=str(out / f"ribbon_{w}_2pl.png"), full_page=False)
                    page.get_by_role("button", name="📐 MTK", exact=True).click(); page.wait_for_timeout(500)
                    page.screenshot(path=str(out / f"ribbon_{w}_menu_open.png")); page.keyboard.press("Escape")
                else:
                    page.screenshot(path=str(out / f"ribbon_{w}_home.png"))
                rec["routes_checked"] = len(res["routes"].get(w, {})); res["widths"][w] = rec
                page.close()
            # Data persistence, mobile settings and privacy clearing (phone viewport).
            page = browser.new_page(viewport=dict(width=390, height=844), is_mobile=True, has_touch=True)
            upload(page, srv.port, ROOT / "validation/mirt_phase3/fixtures/2PL_2D.csv")
            for label in ("Veri Hazırlama ve Betimleme › Betimsel İstatistikler", "Çok Boyutlu MTK", "İki Kategorili Modeller › 2PL"):
                nav(page, label)
            def visible(loc, timeout=20_000):
                try:
                    loc.wait_for(state="visible", timeout=timeout); return True
                except Exception:
                    return False
            # The uploaded items are still offered on the analysis page after navigating elsewhere and back.
            res["checks"]["data_survives_navigation"] = visible(page.get_by_text("Madde sütunları").first) and visible(page.get_by_text("M10", exact=True).first)
            # Settings: inline on this page; if a page uses the sidebar, it must open from the native toggle on a phone.
            toggle = page.locator('[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button').first
            if toggle.is_visible():
                toggle.click(); page.wait_for_timeout(800)
            res["checks"]["mobile_settings_reachable"] = visible(page.get_by_text("Madde sütunları").first) and page.get_by_role("button", name="Python mirt ile hesapla").count() >= 1
            res["checks"]["no_sidebar_page_navigation"] = page.locator('[data-testid="stSidebarNav"]').count() == 0
            page.screenshot(path=str(out / "ribbon_390_settings.png"))
            page.get_by_role("button", name="🔐 Oturum", exact=True).click(); wait_idle(page)
            page.get_by_role("button", name="🗑️ Oturum Verilerini Temizle", exact=True).click()
            page.wait_for_timeout(1_000); wait_idle(page)
            gone = page.get_by_text("M10", exact=True).count() == 0  # uploaded items no longer offered
            page.get_by_role("button", name="🔐 Oturum", exact=True).click(); wait_idle(page)
            res["checks"]["privacy_cleared"] = gone and visible(page.get_by_text("Henüz analiz için veri yüklenmedi.").first)
            page.screenshot(path=str(out / "ribbon_390_after_clear.png"))
            browser.close()
        res["route_count"] = len(res["routes"].get(1440, {}))
        failures = [f for r in res["widths"].values() for f in r["failures"]]
        res["status"] = "PASS" if not failures and all(res["checks"].values()) and res["route_count"] >= 40 else "FAIL"
    except Exception:
        res["error"] = traceback.format_exc()[-3000:]
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ("status", "checks")} | {"route_count": res.get("route_count"),
          "failures": [f for r in res["widths"].values() for f in r["failures"]], "error": res.get("error", "")[-800:]}, ensure_ascii=False, indent=1))
    return res["status"] == "PASS"


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--output", type=Path, required=True)
    sys.exit(0 if main(a.parse_args().output) else 1)
