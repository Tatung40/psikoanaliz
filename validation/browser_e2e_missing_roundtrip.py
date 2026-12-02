"""Real-browser round trip: analysis (Python mirt 2PL) -> missing-data advisor -> Kayıp Veri İşlemleri -> apply ->
return -> run -> Excel export carries missing-data provenance.
python validation/browser_e2e_missing_roundtrip.py --output /tmp/missing-roundtrip   -> result.json
"""
import argparse, io, json, re, sys, traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from validation.browser_e2e_polytomous_dif import Server, download, nav, upload, wait_idle


def data():
    r = np.random.default_rng(20261123); th = r.normal(size=400)
    x = pd.DataFrame((r.random((400, 8)) < 1 / (1 + np.exp(-(th[:, None] - np.linspace(-1, 1, 8))))).astype(float),
                     columns=[f"V{j + 1}" for j in range(8)])
    x.loc[[2, 5], "V4"] = np.nan; return x


def run(out):
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True, exist_ok=True); csv = out / "missing_v4.csv"; data().to_csv(csv, index=False)
    res = {"status": "FAIL", "steps": []}; step = lambda s: res["steps"].append(s)
    with open(out / "server.log", "w") as log, Server(log) as srv, sync_playwright() as p:
        b = p.chromium.launch(args=["--no-sandbox"]); page = b.new_page(accept_downloads=True)
        try:
            upload(page, srv.port, csv); step("uploaded")
            nav(page, "İki Kategorili Modeller › 2PL"); wait_idle(page)
            page.get_by_text("Kayıp veri danışmanı").first.wait_for(timeout=60_000); step("advice shown on 2PL")
            page.get_by_role("button", name="Kayıp Veri İşlemleri'ne git").first.click()
            page.get_by_role("heading", name="🧩 Kayıp Veri Analizi ve Atama", exact=True).wait_for(timeout=60_000)
            page.get_by_role("radio", name=re.compile("^Tam kayıt")).check()
            wait_idle(page); step("missing page reached with listwise selected")
            page.get_by_role("button", name="Seçili yöntemi uygula").click(); wait_idle(page)
            page.get_by_role("button", name="Sonucu analizde kullan ve analiz ekranına dön").wait_for(timeout=60_000)
            processed = pd.read_csv(download(page, "İşlenmiş CSV indir", out))
            pd.testing.assert_frame_equal(processed, data().dropna().reset_index(drop=True), check_dtype=False)
            assert len(processed) == 398 and not processed.isna().any().any()
            step("listwise output verified")
            page.get_by_role("button", name="Sonucu analizde kullan ve analiz ekranına dön").click()
            page.get_by_role("button", name="Orijinal veriye dön").wait_for(timeout=60_000)
            provenance = download(page, "Kayıp veri işlem kaydı", out).read_text(encoding="utf-8-sig")
            assert "satır 400 -> 398" in provenance and "Tam kayıt" in provenance
            page.get_by_role("button", name="Python mirt ile hesapla").wait_for(timeout=60_000); wait_idle(page); step("returned to 2PL with applied-data provenance")
            page.get_by_role("button", name="Python mirt ile hesapla").click(); wait_idle(page)
            page.get_by_role("button", name="Birey yetenekleri — Excel", exact=True).wait_for(timeout=180_000)
            assert not page.locator('[data-testid="stException"]').count()
            step("2PL result export available")
            xlsx = download(page, "Birey yetenekleri — Excel", out); sheets = pd.read_excel(xlsx, sheet_name=None)
            persons = [v for k, v in sheets.items() if k != "Kayıp veri işlemi"][0]
            assert len(persons) == 398, len(persons)                                  # analysed N after listwise
            prov = sheets.get("Kayıp veri işlemi")
            assert prov is not None and "Tam kayıt" in " ".join(map(str, prov.columns)), list(sheets)
            step("Excel export carries provenance"); res["status"] = "PASS"
        except Exception:
            res["error"] = traceback.format_exc()[-1500:]; page.screenshot(path=str(out / "failure.png"), full_page=True)
        finally:
            b.close()
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False)); print(json.dumps(res, ensure_ascii=False)[:600])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--output", default="/tmp/missing-roundtrip")
    sys.exit(0 if run(Path(ap.parse_args().output))["status"] == "PASS" else 1)
