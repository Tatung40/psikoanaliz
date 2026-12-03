"""Real-Chromium first-run acceptance matrix over every routed analysis screen (actual app.py).

For each route, in a fresh browser session: load the route's own deterministic example dataset, press the
primary calculation button ONCE, then inspect what a user gets from that first run: rendered text
(captions/banners/narratives), exceptions, producer-record errors, and the actual downloaded Word, script,
CSV/XLSX and reproducibility ZIP (manifest status, recorded calls) with an offline replay of the ZIP.
Software acceptance only: no calibration campaign, no Monte Carlo, no estimator change.
"""
import argparse, json, os, re, subprocess, sys, time, traceback, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from validation.browser_e2e_polytomous_dif import Server, wait_idle, wait_ready  # noqa: E402

CALC = re.compile(r"^(?:[^\w\s]+\s*)?(?:Hesapla|Rasch Analizini Başlat|Model uyumunu hesapla|Q3 analizini başlat|DIF analizini (?:başlat|çalıştır)|"
                  r"Seçili analizleri çalıştır|Grup farklılık taramasını çalıştır|RSM analizini başlat|GRM formel DIF hesapla|Formel DIF hesapla|"
                  r"G ve D çalışmalarını çalıştır|KTK raporu hesapla|DIF merkezini çalıştır|Eşitlemeyi çalıştır|Analizi çalıştır|"
                  r"GRM / PCM / GPCM model karşılaştırmasını çalıştır|Bootstrap DIF testini çalıştır|Boyutluluk analizini çalıştır|"
                  r"MFRM kestirimini çalıştır|Ağ bağlantılamasını çalıştır|Model sonrası tanıları çalıştır|Grup testini çalıştır|"
                  r"Veriyi Cevap Anahtarına Göre Puanla|Seçili yöntemi uygula|MTK analizini çalıştır|Varsayımları kontrol et|"
                  r"MIRT kestir|(?<=▶️ )Model Karşılaştırması|Zincir eşitlemeyi çalıştır|Eşzamanlı bağlamayı çalıştır|Çok değişkenli G çalışmasını çalıştır)$")
PRODUCER = re.compile(r"(?i)üretici (?:kayd|çağrı)|producer record|yeniden çalıştırınız|Analizi bu oturumda çalıştırınız")
WORD = re.compile(r"(?i)akademik|word|docx")
SCRIPT = re.compile(r"\.py indir|Python kodu|analiz betiği", re.I)
ZIPB = re.compile(r"Veri \+ kod.*ZIP")


def routes():
    from core.example_datasets import analysis_catalog, available
    out = []
    for page in dict.fromkeys(analysis_catalog()):
        sets = available(page)
        if sets:
            out.append((page, sets[0].id, sets[0].title))
    # Equating screens ship their own fixture inputs (used when no file is uploaded).
    out += [(p, "fixture", None) for p in ("Test Eşitleme: KTK", "Test Eşitleme: MTK Bağlantılama", "Test Eşitleme: MTK Puan Eşitleme")]
    return out


def texts(page):
    js = """() => [...document.querySelectorAll('[data-testid=stMain] [data-testid=stCaptionContainer], [data-testid=stMain] [data-testid=stAlert],'
               + '[data-testid=stMain] [data-testid=stMarkdownContainer] > p, [data-testid=stMain] [data-testid=stMarkdownContainer] li')]
               .filter(e => e.offsetParent !== null && !e.closest('[data-testid=stExpander] details:not([open])')
                       && !(e.matches('p, li') && e.closest('[data-testid=stAlert], [data-testid=stCaptionContainer]')))
               .map(e => [e.closest('[data-testid=stAlert]') ? 'banner' : e.closest('[data-testid=stCaptionContainer]') ? 'caption' : 'text', e.innerText.trim()])
               .filter(x => x[1])"""
    return page.evaluate(js)


def pick_example(page, title):
    box = page.locator('[data-testid=stSelectbox]').filter(has_text="Örnek veri seti").first
    if not box.is_visible():
        for holder in (page.locator('[data-testid=stExpander]').filter(has=box).last,
                       page.locator('[data-testid=stExpander]').filter(has_text="Örnek Veri Setleri").first):
            if box.is_visible() or not holder.count():
                break
            holder.locator("summary").first.scroll_into_view_if_needed()
            holder.locator("summary").first.click(); time.sleep(.5)
    box.scroll_into_view_if_needed(); box.click()
    page.keyboard.type(title); time.sleep(.4); page.keyboard.press("Enter")
    time.sleep(1); wait_idle(page, 300_000)


def prepare(page):
    """Route preconditions a user must set explicitly: page-level sample load, acknowledgement boxes and anchors."""
    main = page.locator('[data-testid=stMain]')
    for name in ("Örnek veriyi yükle", "Platformda yüklü veriyi kullan"):
        load = main.get_by_role("button", name=name, exact=True)
        flag = "__loaded_" + str(abs(hash(name)))
        if load.count() and load.first.is_enabled() and not page.evaluate(f"window.{flag} === true"):
            load.first.click(); page.evaluate(f"window.{flag} = true"); time.sleep(1); wait_idle(page, 300_000)
    for box in main.locator('[data-testid=stCheckbox]').filter(has_text=re.compile(r"kabul ediyorum|onaylıyorum|Platformda yüklü veriyi kullan", re.I)).all():
        if box.locator('input').count() and not box.locator('input').first.is_checked():
            box.locator('label').first.click(); time.sleep(.6); wait_idle(page, 120_000)
    for exp in main.locator('[data-testid=stExpander]').all():          # method panels a user opens to choose methods
        head = exp.locator("summary").first
        if re.search(r"Uyum|Puanlar|Farklılık|Farkları", head.inner_text()) and exp.locator("details[open]").count() == 0:
            head.click(); time.sleep(.4)
    methods = main.locator('[data-testid=stMultiSelect]').filter(has_text=re.compile(r"^Yöntemler"))
    if methods.count() and sum(m.locator('[data-tag]').count() for m in methods.all()) == 0:
        holder = main.locator('[data-testid=stExpander]').filter(has=methods.first).first
        if holder.count() and holder.locator("details[open]").count() == 0:
            holder.locator("summary").first.click(); time.sleep(.5)
        methods.first.locator('input').first.click(); time.sleep(.4)
        opt = page.locator('[role=option]').first
        if opt.count():
            opt.click(); time.sleep(.6); wait_idle(page, 120_000)
        page.keyboard.press("Escape"); time.sleep(.3)
    items = main.locator('[data-testid=stMultiSelect]').filter(has_text=re.compile(r"madde", re.I)).filter(
        has_not_text=re.compile(r"çapa", re.I)).first
    n_items = items.locator('[data-tag]').count() if items.count() else 0
    for ms in main.locator('[data-testid=stMultiSelect]').filter(has_text=re.compile(r"çapa", re.I)).all():
        tags = ms.locator('[data-tag]').count()
        if 2 <= tags < max(n_items, 3):
            continue
        ms.locator('input').first.click(); time.sleep(.3)
        for _ in range(tags):
            page.keyboard.press("Backspace"); time.sleep(.15)
        page.keyboard.press("Escape"); time.sleep(.6); wait_idle(page, 120_000)
        for _ in range(2):
            ms.locator('input').first.click(); time.sleep(.4)
            opt = page.locator('[role=option]').first
            if not opt.count():
                break
            opt.click(); time.sleep(.6); wait_idle(page, 120_000)
        page.keyboard.press("Escape"); time.sleep(.3)


def buttons(page):
    return [t.strip() for t in page.locator('[data-testid=stMain] button, [data-testid=stSidebar] button').all_inner_texts() if t.strip()]


def open_sidebar(page):
    ctl = page.locator('[data-testid=stExpandSidebarButton], [data-testid=stSidebarCollapsedControl] button').first
    if ctl.count() and ctl.is_visible():
        ctl.click(); time.sleep(.8)


def close_sidebar(page):
    """Phone viewport: the expanded sidebar overlays the results; close it as a user would."""
    if page.viewport_size["width"] >= 768 or not page.locator('[data-testid=stSidebar][data-collapsed=false]').count():
        return
    page.locator('[data-testid=stSidebarHeader]').first.hover()
    for sel in ('[data-testid=stSidebarCollapseButton] button', '[data-testid=stSidebarCollapseButton]',
                'button[aria-label="Collapse sidebar"]', '[data-testid=stSidebar] [data-testid=stBaseButton-headerNoPadding]'):
        btn = page.locator(sel).first
        if btn.count():
            btn.click(force=True); time.sleep(.8)
            if not page.locator('[data-testid=stSidebar][data-collapsed=false]').count():
                return


def save(page, name, out):
    close_sidebar(page)
    btn = page.locator('[data-testid=stMain] [data-testid=stDownloadButton] button').filter(has_text=name).first
    if not btn.is_visible():                                # result tabs: open the tab that holds the download
        for tab in page.locator('[data-testid=stMain] [role=tab]').all():
            tab.click(); time.sleep(.5)
            if btn.is_visible():
                break
    with page.expect_download(timeout=180_000) as d:
        btn.click()
    target = out / d.value.suggested_filename
    d.value.save_as(target)
    return target


def replay(zip_path, out, timeout):
    dest = out / (zip_path.stem + "_offline")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
        manifest = next((json.loads(z.read(n)) for n in z.namelist() if n.endswith("analysis-input.json")), {})
    t = time.time()
    try:
        r = subprocess.run([sys.executable, "-I", "analysis.py"], cwd=dest, capture_output=True, text=True, timeout=timeout)
        status = "PASS" if r.returncode == 0 else "FAIL"
        err = r.stderr[-400:]
    except subprocess.TimeoutExpired:
        status, err = "BLOCKED(timeout)", ""
    return manifest, status, round(time.time() - t, 1), err


def run_route(browser, port, route, dataset, title, out, mobile, replay_timeout):
    vp = dict(width=390, height=844) if mobile else dict(width=1440, height=1000)
    ctx = browser.new_context(viewport=vp, is_mobile=mobile, has_touch=mobile, accept_downloads=True)
    page = ctx.new_page()
    rec = dict(route=route, dataset=dataset, device="mobile" if mobile else "desktop", status="FAIL")
    try:
        from urllib.parse import quote
        page.goto(f"http://127.0.0.1:{port}/?sayfa={quote(route)}"); wait_ready(page, 120_000); wait_idle(page, 120_000)
        page.locator('[data-testid=stMain] [data-testid=stExpander], [data-testid=stMain] [data-testid=stAlert]').first.wait_for(
            state="attached", timeout=60_000); time.sleep(1)
        rec["before"] = texts(page)
        if title:
            pick_example(page, title)
        rec["loaded"] = page.get_by_text("Önce veri yükleyin", exact=False).count() == 0
        calc, deadline = [], time.time() + 45
        while not calc and time.time() < deadline:
            wait_idle(page, 300_000)
            for exp in page.locator('[data-testid=stMain] [data-testid=stExpander]').all():
                head = exp.locator("summary").first
                if re.search(r"(?i)çalıştır|analiz", head.inner_text()) and exp.locator("details[open]").count() == 0:
                    head.click(); time.sleep(.4)
            prepare(page)
            calc = [b for b in buttons(page) if CALC.match(b)]
            if not calc:
                time.sleep(2)
        rec["calc_button"] = calc[0] if calc else None
        if calc:
            label = re.compile("^" + re.escape(calc[0]) + "$")
            target = page.locator('[data-testid=stMain] button').filter(has_text=label).filter(visible=True).first
            if mobile and target.count():
                close_sidebar(page)                               # a phone user closes the overlay sidebar first
            if not target.count():
                hidden = page.locator('[data-testid=stMain] button').filter(has_text=label).first
                if hidden.count():                      # inside a collapsed expander: open it like a user
                    holder = page.locator('[data-testid=stMain] [data-testid=stExpander]').filter(has=hidden).last
                    holder.locator("summary").first.click(); time.sleep(.6)
                    target = page.locator('[data-testid=stMain] button').filter(has_text=label).filter(visible=True).first
            if not target.count():
                open_sidebar(page)
                target = page.locator('[data-testid=stSidebar] button').filter(has_text=label).first
                target.scroll_into_view_if_needed()
            for _ in range(15):
                if not target.is_disabled():
                    break
                time.sleep(1); wait_idle(page, 120_000); prepare(page)
            if target.is_disabled():
                engine = page.get_by_text(re.compile(r"motoru kullanılamıyor|paketi kurulu değil", re.I)).count()
                rec["blocked_reason"] = ("runtime unavailable: " + page.get_by_text(re.compile(r"kurulu değil", re.I)).first.inner_text()[:120]
                                         if engine else "calculation button disabled after required inputs")
                if engine:
                    rec["status"] = "BLOCKED"; return rec
            target.click(timeout=20_000)
            time.sleep(1.5); wait_idle(page, 900_000); time.sleep(2); wait_idle(page, 900_000)
        rec["exceptions"] = page.locator('[data-testid=stException]').all_inner_texts()[:3]
        rec["after"] = texts(page)
        rec["producer_errors"] = [t for _, t in rec["after"] if PRODUCER.search(t)]
        dl = [t.strip() for t in page.locator('[data-testid=stMain] [data-testid=stDownloadButton] button').all_inner_texts()]
        rec["downloads"] = dl
        word = [d for d in dl if WORD.search(d)]
        rec["docx"] = rec["script"] = rec["zip"] = rec["replay"] = "N/A"
        if word:
            path = save(page, word[0], out)
            from docx import Document
            doc = Document(path); rec["docx"] = f"PASS ({len(doc.paragraphs)} ¶, {len(doc.tables)} tablo)"
        script = [d for d in dl if SCRIPT.search(d)]
        if script:
            code = save(page, script[0], out).read_text()
            rec["script"] = "PASS" if "MANIFEST" in code else "FAIL"
        zips = [d for d in dl if ZIPB.search(d)]
        if zips:
            zp = save(page, zips[0], out)
            manifest, status, secs, err = replay(zp, out, replay_timeout)
            rec["manifest_status"], rec["unsupported"] = manifest.get("status"), manifest.get("unsupported")
            rec["recorded_calls"] = [c["module"].split(".")[-1] + "." + c["function"] for c in manifest.get("calls", [])]
            rec["zip"] = "PASS" if manifest.get("status") == "GENERATED / UNVERIFIED" and not manifest.get("unsupported") else "FAIL"
            rec["replay"], rec["replay_seconds"], rec["replay_error"] = status, secs, err
        tabular = [d for d in dl if re.search(r"CSV|Excel|XLSX", d, re.I)]
        rec["tabular_downloads"] = len(tabular)
        bad = rec["exceptions"] or rec["producer_errors"] or (word and not rec["docx"].startswith("PASS")) \
            or rec["script"] == "FAIL" or rec["zip"] == "FAIL" or rec["replay"] == "FAIL"
        ran = bool(calc) or bool(word) or bool(script)
        rec["status"] = "FAIL" if bad else ("PASS" if ran else "UNTESTED")
        page.screenshot(path=str(out / f"{re.sub(r'[^A-Za-z0-9]+', '_', route)}_{rec['device']}.png"), full_page=True)
    except Exception:
        rec["error"] = traceback.format_exc()[-1500:]
    finally:
        ctx.close()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--devices", default="desktop,mobile")
    ap.add_argument("--replay-timeout", type=int, default=420)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright
    selected = [r for r in routes() if not a.only or re.search(a.only, r[0])]
    results = []
    with (a.output / "server.log").open("w") as log, Server(log) as srv, sync_playwright() as pw:
        browser = pw.chromium.launch()
        for route, dataset, title in selected:
            for device in a.devices.split(","):
                rec = run_route(browser, srv.port, route, dataset, title, a.output, device == "mobile", a.replay_timeout)
                results.append(rec)
                print(json.dumps({k: rec.get(k) for k in ("route", "device", "status", "calc_button", "docx", "script", "zip", "replay")},
                                 ensure_ascii=False), flush=True)
                (a.output / "matrix.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
        browser.close()


if __name__ == "__main__":
    main()
