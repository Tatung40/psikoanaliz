"""Real-browser clean-UI check, desktop (1440x900) and mobile (390x844): pre-analysis pages and a 2PL result show no
certification banners, validation paths, engine versions or internal identifiers; no horizontal overflow on mobile.
python validation/browser_e2e_clean_ui.py --output /tmp/clean-ui   -> result.json + screenshots
"""
import argparse, json, re, sys, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from validation.browser_e2e_irt_single_click_mobile import data
from validation.browser_e2e_polytomous_dif import Server, nav, upload, wait_idle

FORBIDDEN = re.compile(r"CERTIFIED|WITHHELD|GENERATED / UNVERIFIED|NOT EXECUTED|validation/|PythonMirtResult|Python mirt 1\.\d|"
                       r"Teknik ve Bilimsel Doğrulama|tol ≤|\bcore\.\w+")
ROUTES = ["Test ve Madde Analizi", "Boyutluluk ve Model Varsayımları", "Çok Kategorili Modeller", "İki Kategorili MTK DIF",
          "Çok Boyutlu MTK", "MTK Bağlantılama ve Eşitleme › Puan Eşitleme", "G ve D Çalışmaları", "Puanlayıcı Güvenirliği ve Uyum",
          "İki Kategorili Modeller › 2PL"]


def body(page):
    return page.evaluate("""() => { const m = document.querySelector('[data-testid=stMain]').cloneNode(true);
        m.querySelectorAll('[data-testid=stCode], [data-testid=stJson]').forEach(e => e.remove()); return m.innerText; }""")


def run(out):
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True); csv = out / "binary.csv"; data().to_csv(csv, index=False)
    res = {"status": "FAIL", "checks": {}}
    with open(out / "server.log", "w") as log, Server(log) as srv, sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"])
        try:
            for name, vp, mobile in (("desktop", (1440, 900), False), ("mobile", (390, 844), True)):
                page = b.new_page(viewport=dict(width=vp[0], height=vp[1]), is_mobile=mobile, has_touch=mobile)
                errors = []; page.on("pageerror", lambda e: errors.append(str(e)))
                upload(page, srv.port, csv)
                for route in ROUTES:
                    nav(page, route); wait_idle(page)
                    hits = FORBIDDEN.findall(body(page))
                    res["checks"][f"{name}:{route}:pre"] = hits or "clean"
                    assert not hits, (name, route, hits)
                    if mobile:
                        ov = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                        assert ov <= 1, (route, f"horizontal overflow {ov}px")
                page.get_by_role("button", name="Python mirt ile hesapla").click(); wait_idle(page)
                page.get_by_text("Kestirim yakınsadı").first.wait_for(timeout=180_000); wait_idle(page)
                boxes = page.locator("[data-testid=stAlertContentInfo], [data-testid=stAlertContentSuccess]").count()
                assert boxes == 0, (name, f"{boxes} info/success boxes after analysis")
                hits = FORBIDDEN.findall(body(page)); res["checks"][f"{name}:2PL:post"] = hits or "clean"
                assert not hits, (name, "2PL post", hits)
                page.get_by_role("button", name="Excel — tüm tablolar", exact=True).first.wait_for(state="attached", timeout=60_000)   # exports intact
                page.screenshot(path=str(out / f"{name}_2pl_result.png"), full_page=True)
                assert page.locator("[data-testid=stMain] [data-testid=stCode]").count() == 0, "script block below results"
                page.get_by_role("button", name="Analiz Betikleri").click()
                dialog = page.get_by_role("dialog"); dialog.wait_for(timeout=30_000)
                assert "fit_python_mirt" in dialog.locator("[data-testid=stCode]").first.inner_text()
                if mobile:
                    assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 1
                page.screenshot(path=str(out / f"{name}_scripts_dialog.png"))
                page.keyboard.press("Escape"); dialog.wait_for(state="hidden", timeout=10_000)
                res["checks"][f"{name}:scripts_dialog"] = "modal, closed by default"
                assert not errors, errors
                page.close()
            res["status"] = "PASS"
        except Exception:
            res["error"] = traceback.format_exc()[-1500:]
        finally:
            b.close()
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res, ensure_ascii=False)[:1500])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--output", default="/tmp/clean-ui")
    sys.exit(0 if run(Path(ap.parse_args().output))["status"] == "PASS" else 1)
