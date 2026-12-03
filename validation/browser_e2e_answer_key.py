"""Real-browser answer-key workflow, desktop and mobile: upload -> raw multiple-choice -> key -> score -> IRT.

python validation/browser_e2e_answer_key.py --data FILE --key KEY --output DIR
Without --data a synthetic multiple-choice file is generated (CI); real participant data is only read locally.
"""
import argparse, json, sys, traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from validation.browser_e2e_polytomous_dif import Server, nav, upload, wait_idle, wait_converged

MC = "Çoktan Seçmeli Ham Yanıtlar (Cevap anahtarı ile puanlanacak)"


def synthetic(path):
    rng = np.random.default_rng(11); key = "EBDACBDAEC"
    theta = rng.normal(size=400); b = np.linspace(-1.5, 1.5, len(key))
    right = rng.random((400, len(key))) < 1 / (1 + np.exp(-1.3 * (theta[:, None] - b)))
    wrong = rng.choice(list("ABCDE"), size=right.shape)
    x = pd.DataFrame(np.where(right, np.array(list(key)), wrong), columns=[f"madde{i+1}" for i in range(len(key))]).astype(object)
    x[rng.random(x.shape) < .05] = np.nan; x.iloc[3, 2] = "H"
    x.to_excel(path, index=False); return key


COLS = []


def run(out, data=None, key=None, models=("2PL", "3PL")):
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True)
    if data is None:
        data = out / "synthetic_mc.xlsx"; key = synthetic(data)
    COLS[:] = list(pd.read_excel(data, nrows=1).columns)
    res = {"status": "FAIL", "steps": []}
    with open(out / "server.log", "w") as log, Server(log) as srv, sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"])
        try:
            for name, vp, mobile in (("desktop", (1440, 900), False), ("mobile", (390, 844), True)):
                page = b.new_page(viewport=dict(width=vp[0], height=vp[1]), is_mobile=mobile, has_touch=mobile)
                errors = []; page.on("pageerror", lambda e: errors.append(str(e)))
                upload(page, srv.port, data); wait_idle(page)
                page.get_by_text(MC, exact=True).click(); wait_idle(page)     # explicit format choice
                box = page.get_by_label(f"Cevap anahtarı ({len(key)} madde", exact=False)
                box.wait_for(timeout=30_000)                                 # appears immediately, same run
                res["steps"].append(f"{name}: key input visible after one selection")
                box.fill(key); box.press("Enter"); wait_idle(page)            # Enter applies the key (callback)
                first = page.locator("input[aria-label='" + COLS[0] + "']").first
                page.wait_for_function("([el, v]) => el.value === v", arg=[first.element_handle(), key[0]], timeout=30_000)
                res["steps"].append(f"{name}: key applied to item fields")
                inv = page.get_by_text("Eksik yanıt say", exact=True)
                if inv.count():
                    inv.click(); wait_idle(page)
                page.get_by_role("button", name="🎯 Veriyi Cevap Anahtarına Göre Puanla").click(); wait_idle(page)
                # Zero-theory UI: no success banner; the scored-data export is the observable result.
                page.get_by_role("button", name="⬇️ Puanlanmış Veri Seti — CSV").wait_for(timeout=60_000)
                res["steps"].append(f"{name}: scored")
                if mobile:
                    ov = page.evaluate("document.documentElement.scrollWidth - window.innerWidth"); assert ov <= 1, f"overflow {ov}px"
                for m in models:
                    nav(page, f"İki Kategorili Modeller › {m}"); wait_idle(page)
                    page.get_by_role("button", name="Hesapla").click(); wait_idle(page)
                    wait_converged(page, out, timeout=600_000)
                    page.get_by_text("Birey Yetenek Kestirimleri").first.wait_for(timeout=60_000)
                    page.get_by_role("button", name="Analiz Betikleri").wait_for(timeout=120_000)
                    res["steps"].append(f"{name}: {m} converged, person abilities shown, scripts button present")
                page.screenshot(path=str(out / f"{name}_answer_key_irt.png"), full_page=False)
                assert not errors, errors
                page.close()
            res["status"] = "PASS"
        except Exception:
            res["error"] = traceback.format_exc()[-1500:]
            try:
                pg = b.contexts[-1].pages[-1]; pg.screenshot(path=str(out / "failure.png"), full_page=True)
                res["alerts"] = pg.locator("[data-testid=stAlert], [data-testid=stCaptionContainer]").all_inner_texts()[-8:]
            except Exception:
                pass
        finally:
            b.close()
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res, ensure_ascii=False)[:1500])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--key"); ap.add_argument("--output", default="/tmp/answer-key")
    a = ap.parse_args()
    sys.exit(0 if run(Path(a.output), Path(a.data) if a.data else None, a.key)["status"] == "PASS" else 1)
