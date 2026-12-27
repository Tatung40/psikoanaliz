"""Real-browser (Playwright + installed Chromium) end-to-end checks for polytomous IRT, RSM and DIF.

Each flow starts a fresh Streamlit server, uploads an independently simulated CSV through the real
file input, selects the model in the UI, runs the analysis, checks that charts render, downloads the
CSV/XLSX through the browser, reopens the files and compares them with values computed directly in
this process from the same data (deterministic estimators). Synthetic data only; no respondent IDs.
Run: PYTHONPATH=. python validation/browser_e2e_polytomous_dif.py --output DIR
"""
import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


class Server:
    def __init__(self, log, python=None):
        self.port = free_port(); self.log = log; self.python = python or sys.executable
    def __enter__(self):
        self.proc = subprocess.Popen([self.python, "-m", "streamlit", "run", "app.py", f"--server.port={self.port}",
                                      "--server.headless=true", "--server.fileWatcherType=none",
                                      "--browser.gatherUsageStats=false"], cwd=ROOT, stdout=self.log, stderr=self.log)
        end = time.monotonic() + 60
        while True:
            try:
                urlopen(f"http://127.0.0.1:{self.port}/_stcore/health", timeout=1).read(); return self
            except OSError:
                if time.monotonic() > end:
                    raise TimeoutError("Streamlit did not start")
                time.sleep(.3)
    def __exit__(self, *a):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def upload(page, port, csv):
    page.goto(f"http://127.0.0.1:{port}")
    nav(page, "Veri Yükleme")
    page.locator("input[type=file]").first.set_input_files(str(csv))
    # Zero-theory UI: no success banner; the loaded-data preview section is the observable state.
    page.get_by_text("Veri Seti Önizleme ve Değişken Tanımlama").first.wait_for(timeout=60_000)


def ribbon_menus():
    """Primary section labels, read from app.py (single source of truth; no hand-kept route map)."""
    return list(nav_sections())


def nav_sections():
    """{section: [screen family labels]} in display order. A section with one family opens it directly."""
    from validation.browser_localization_routes import route_catalog
    return {section: [label for label, _ in entries] for section, entries in route_catalog()[0].items()}


def nav(page, label):
    """Navigate through the visible section list as a real user would.
    "Entry › Method" opens the menu entry, then picks the method in the shared family selector."""
    label, _, method = label.partition(" › ")
    menu = _nav(page, label)
    if method:
        page.locator('[data-testid="stButtonGroup"]').first.get_by_text(method, exact=True).click()
        page.wait_for_timeout(800); wait_idle(page)
    return menu


def wait_ready(page, timeout=60_000):
    """Positive app readiness: websocket CONNECTED, script notRunning, no status widget. wait_idle alone also passes in
    the 'initial'/'CONNECTING' state before the first render, so a click there can be swallowed by the first run."""
    page.wait_for_function("""() => { const a = document.querySelector('[data-testid=stApp]');
        return a && a.getAttribute('data-test-connection-state') === 'CONNECTED'
            && a.getAttribute('data-test-script-state') === 'notRunning'
            && !document.querySelector('[data-testid=stStatusWidget]'); }""", timeout=timeout)


def nav_panel(page, timeout=10_000):
    """The visible section list: the sidebar, or on phones the body of the Menu popover (opened here)."""
    from playwright.sync_api import expect
    if page.viewport_size["width"] > 768:
        return page.locator(".st-key-ep_nav:visible")
    panel = page.locator('[data-testid="stPopoverBody"]:visible').filter(has=page.locator(".st-key-ep_nav_m"))
    if not panel.count():
        button = page.locator(".st-key-ep_menu button:visible")
        button.wait_for(state="visible", timeout=timeout)
        button.click()
        expect(button).to_have_attribute("aria-expanded", "true", timeout=timeout)
    expect(panel).to_have_count(1, timeout=timeout)
    return panel


def open_menu(page, menu, timeout=10_000, render_timeout=60_000):
    """Shared navigation contract (used by _nav and the route audit's menu_routes).

    Positive readiness, exactly one visible section list, then one real click that must report the section as open.
    Hidden copies of the list are excluded, never picked by position. Returns (section control, section body); the body
    is None for a section that opens its only screen directly, and that control has not been clicked."""
    from playwright.sync_api import expect
    wait_ready(page, render_timeout)
    page.locator(".st-key-ep_nav:visible, .st-key-ep_menu button:visible").first.wait_for(state="visible", timeout=render_timeout)
    panel = nav_panel(page, timeout)
    expect(panel).to_have_count(1, timeout=timeout)
    section = panel.locator("details").filter(has=page.locator("summary").get_by_text(menu, exact=True))
    if not section.count():
        button = panel.locator("button").filter(has=page.get_by_text(menu, exact=True))
        expect(button).to_have_count(1, timeout=timeout)
        expect(button).to_be_enabled(timeout=timeout)
        return button, None
    expect(section).to_have_count(1, timeout=timeout)
    summary = section.locator("summary")
    if section.get_attribute("open") is None:
        summary.click()
    expect(section).to_have_attribute("open", "", timeout=timeout)
    expect(section.get_by_role("button").first).to_be_visible(timeout=timeout)
    wait_ready(page, render_timeout)
    return summary, section


def close_menu(page, button, timeout=10_000):
    """Phones: Escape closes the Menu popover. Closure is not asserted here, because Streamlit does not always deliver
    Escape once focus left the popover; nav_panel reuses a list that is still open. The sidebar stays in place."""
    page.keyboard.press("Escape")
    wait_ready(page)


def _nav(page, label):
    """Open the section that holds the label like a user (open_menu) and click it once."""
    for menu, labels in nav_sections().items():
        if label not in labels and label != menu:
            continue
        button, body = open_menu(page, menu)
        target = button if body is None else body.get_by_role("button", name=label, exact=True)
        target.click()
        page.wait_for_timeout(800)
        wait_idle(page)
        return menu
    raise AssertionError(f"Route {label!r} is not reachable from any section")


def wait_idle(page, timeout=180_000):
    page.wait_for_function("() => !document.querySelector('[data-testid=stStatusWidget]')", timeout=timeout)


def click_ready(page, name, timeout=60_000):
    """Wait for full actionability, then dispatch exactly one real click."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
    btn = page.get_by_role("button", name=name)
    deadline = time.monotonic() + timeout / 1000
    last = None

    def remaining():
        ms = int((deadline - time.monotonic()) * 1000)
        if ms <= 0:
            raise TimeoutError(f"{name!r} readiness deadline exhausted")
        return ms

    while time.monotonic() < deadline:
        try:
            wait_idle(page, timeout=min(30_000, remaining()))
            btn.click(trial=True, timeout=min(5_000, remaining()))
        except PlaywrightTimeoutError as exc:
            last = exc
            ms = int((deadline - time.monotonic()) * 1000)
            if ms <= 0:
                break
            page.wait_for_timeout(min(400, ms))
            continue
        # Never retry an ambiguous real click.
        btn.click(timeout=min(10_000, remaining()))
        return
    raise TimeoutError(f"{name!r} not actionable: {last}")


def wait_converged(page, outdir, timeout=180_000):
    """Fresh result of the current run: the summary export appears only after estimation finishes.
    Public exports deliberately omit repeated convergence diagnostics."""
    import pandas as pd
    page.get_by_role("button", name="Model özeti — CSV", exact=True).first.wait_for(timeout=timeout)
    page_text = page.locator("body").inner_text()
    blocking = (
        "Kestirim yakınsamadı",
        "Yakınsama durumu doğrulanamadı",
        "Estimation did not converge",
        "Convergence status could not be verified",
    )
    assert not any(message in page_text for message in blocking)
    summary = pd.read_csv(download(page, "Model özeti — CSV", outdir))
    assert not summary.empty and "Yakınsama" not in summary.columns
    return summary


def download(page, label, outdir):
    wait_idle(page)
    with page.expect_download(timeout=60_000) as d:
        page.get_by_role("button", name=label).first.click()
    target = Path(outdir) / d.value.suggested_filename
    target.parent.mkdir(parents=True, exist_ok=True)
    d.value.save_as(target)
    return target


def ordinal_data(seed=1, n=500, k=8, C=4):
    from validation.polytomous_mc_study import probs
    from scipy.special import expit
    rng = np.random.default_rng(seed); th = rng.standard_normal(n)
    a = np.linspace(.8, 1.8, k); b = np.linspace(-1, 1, k)[:, None] + np.linspace(-1, 1, C - 1)[None, :]
    cum = np.concatenate([np.ones((n, k, 1)), expit(a[None, :, None] * (th[:, None, None] - b[None])), np.zeros((n, k, 1))], 2)
    P = cum[..., :-1] - cum[..., 1:]
    x = (rng.random((n, k))[..., None] > np.cumsum(P, 2)).sum(2)
    return pd.DataFrame(x, columns=[f"I{j + 1}" for j in range(k)])


def reopen_result_panels(page):
    """A late Streamlit rerun can remount a verified-open panel collapsed (seen on main too, ~1/9 MH runs):
    after the app is idle, reopen any collapsed result panel (bounded, verified) before inspecting its content."""
    from playwright.sync_api import expect
    wait_idle(page)
    panels=page.locator('[class*="st-key-result_panel_"] [data-testid=stExpander] > details:visible')
    for i in range(panels.count()):
        panel=panels.nth(i)
        for _ in range(3):
            if panel.evaluate('d => d.open'):break
            panel.locator('summary').click()
            try:expect(panel).to_have_js_property('open',True,timeout=5_000)
            except AssertionError:continue
        expect(panel).to_have_js_property('open',True)


def verify_result_panels(page,diagnostic_path=None):
    try:return _verify_result_panels(page)
    except Exception:
        if diagnostic_path is not None:diagnostic_path.write_text(page.content(),encoding='utf-8')
        raise


def _verify_result_panels(page):
    """Real frontend toggles; use the already-fitted flow, never add calibration."""
    import re
    from playwright.sync_api import expect
    # Closed content can lazy-mount; identify the public keyed output block,
    # rather than requiring a chart/dataframe descendant before opening it.
    panels=page.locator('[class*="st-key-result_panel_"] [data-testid=stExpander] > details:visible')
    panels.first.wait_for(state='visible',timeout=60_000)
    visible=[panels.nth(i) for i in range(panels.count())]
    assert visible,'No collapsible result panel'
    assert all(panel.get_attribute('open') is None for panel in visible),'Results must start collapsed'
    assert all(panel.locator('[data-testid=stExpander]').count()==0 for panel in visible),'Nested result expander'
    first=visible[0];summary=first.locator('summary')
    summary.click();expect(first).to_have_js_property('open',True)
    first.locator('[data-testid=stExpanderDetails]').first.wait_for(state='visible',timeout=60_000)
    if len(visible)>1:assert visible[1].get_attribute('open') is None
    summary.click();expect(first).to_have_js_property('open',False)
    expect(first.locator('[data-testid=stExpanderDetails]').first).to_be_hidden()
    page.get_by_role('button',name=re.compile(r'Akademik Rapor$')).first.wait_for(state='visible',timeout=60_000)
    # Existing scientific checks below still inspect fully rendered charts/tables.
    # A click that lands while the preceding close animation is still running can be swallowed by Streamlit;
    # verify every reopen and retry the click (bounded) instead of assuming the panel opened.
    for panel in visible:
        for _ in range(3):
            if panel.evaluate('d => d.open'):break
            panel.locator('summary').click()
            try:expect(panel).to_have_js_property('open',True,timeout=5_000)
            except AssertionError:continue
        expect(panel).to_have_js_property('open',True)
    return {'closed_by_default':True,'open_close_round_trip':True,'panels':len(visible)}


def flow_polytomous(browser, outdir, log, models=("GRM", "PCM", "GPCM", "NRM")):
    import mirt
    data = ordinal_data(); csv = outdir / "poly_ordinal.csv"; data.to_csv(csv, index=False)
    nominal = data.replace({0: "A", 1: "B", 2: "C", 3: "D"}); ncsv = outdir / "poly_nominal.csv"
    nominal.to_csv(ncsv, index=False)
    records = []
    for model, src, frame in (("GRM", csv, data), ("PCM", csv, data), ("GPCM", csv, data), ("NRM", ncsv, nominal)):
        if model not in models:
            continue
        rec = {"flow": "B14 polytomous", "model": model, "status": "FAILED"}
        page = None
        try:
            with Server(log) as srv:
                page = browser.new_page(accept_downloads=True)
                upload(page, srv.port, src)
                nav(page, "Çok Kategorili Modeller › Model Karşılaştırması")
                page.locator("[data-testid=stRadio]").get_by_text(model, exact=True).first.click(); wait_idle(page)
                if model == "NRM":
                    box = page.get_by_label("Nominal seçenekler (virgülle)")
                    box.fill("A,B,C,D"); box.press("Enter"); wait_idle(page)
                click_ready(page, "Hesapla")
                page.get_by_role("button", name="Madde parametrelerini CSV indir").wait_for(timeout=180_000)
                wait_idle(page)
                rec['panels']=verify_result_panels(page,outdir/f'{model}_panel_dom.html')
                charts = page.locator("[data-testid=stVegaLiteChart], [data-testid=stArrowVegaLiteChart], .vega-embed").count()
                path = download(page, "Madde parametrelerini CSV indir", outdir / model)
                got = pd.read_csv(path)
                from core.irt_python_mirt_adapter import fit_python_mirt  # the application's engine path
                ref_fit = fit_python_mirt(np.asarray(frame.replace({"A": 0, "B": 1, "C": 2, "D": 3}), int), model=model,
                                      n_categories=4).fit
                ref = ref_fit.coef_with_se().reset_index()
                num = [c for c in ref.columns if pd.api.types.is_numeric_dtype(ref[c])]
                diff = float(np.nanmax(np.abs(got[num].to_numpy(float) - ref[num].to_numpy(float))))
                ppath = download(page, "Kişi yeteneklerini CSV indir", outdir / model)
                xpath = download(page, "B14 tüm tablolar Excel", outdir / model)
                coded = np.asarray(frame.replace({"A": 0, "B": 1, "C": 2, "D": 3}), int)
                theta_ref = np.asarray(mirt.fscores(ref_fit, coded, method="EAP", n_quadpts=241).theta, float).reshape(-1)  # the default 49 nodes miss PCM by 1.5e-4
                dtheta = float(np.abs(pd.read_csv(ppath)["θ"].to_numpy() - theta_ref).max())
                sheets = pd.read_excel(xpath, sheet_name=None)
                plotly = page.locator("[data-testid=stPlotlyChart]").count()
                rec.update(charts=int(charts), plotly_charts=int(plotly), download=path.name, rows=len(got),
                           max_abs_diff_vs_direct_fit=diff, max_abs_diff_theta=dtheta, xlsx_sheets=list(sheets),
                           status="PASS" if diff < 1e-6 and dtheta < 1e-6 and len(got) == 8 and charts > 0
                           and plotly > 0 and {"Kişi Yetenekleri", "Bilgi Fonksiyonları"} <= set(sheets) else "FAIL")
                page.screenshot(path=str(outdir / f"{model}.png"), full_page=True)
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        finally:
            if page is not None:
                page.close()
        records.append(rec)
    return records


def flow_rsm(browser, outdir, log):
    from core import irt_rsm as R
    x = R.simulate(np.linspace(-1.2, 1.2, 8), np.array([-1., 0., 1.]), 600, 1.1, seed=5)
    data = pd.DataFrame(x, columns=[f"I{j + 1}" for j in range(8)]); csv = outdir / "rsm.csv"; data.to_csv(csv, index=False)
    rec = {"flow": "RSM", "model": "RSM", "status": "FAILED"}
    try:
        with Server(log) as srv:
            page = browser.new_page(accept_downloads=True)
            upload(page, srv.port, csv)
            nav(page, "Çok Kategorili Modeller › RSM")
            click_ready(page, "▶️ RSM analizini başlat")
            # wait_idle can return before the click starts its server run. Switching
            # tabs then can interrupt estimation; require a result-only export first.
            # It lives in the inactive download tab, so wait for attachment, not visibility.
            page.get_by_role("button", name="XLSX — tüm RSM tabloları", exact=True,
                             include_hidden=True).wait_for(state="attached", timeout=180_000)
            wait_ready(page, timeout=180_000)
            page.get_by_role("tab", name="📈 Grafikler").click()
            wait_ready(page)
            rec['panels']=verify_result_panels(page,outdir/'RSM_panel_dom.html')
            page.locator("[data-testid=stPlotlyChart]").first.wait_for(timeout=60_000)
            charts = page.locator("[data-testid=stPlotlyChart]").count()
            page.get_by_role("tab", name="📦 İndirme").click()
            xlsx = download(page, "XLSX — tüm RSM tabloları", outdir / "rsm")
            pcsv = download(page, "CSV — madde konumları", outdir / "rsm")
            sheets = pd.read_excel(xlsx, sheet_name=None)
            direct = R.fit(data)
            d_x = float(np.abs(sheets["Madde konumları"]["Konum (δ)"].to_numpy() - direct["delta"]).max())
            d_c = float(np.abs(pd.read_csv(pcsv)["Konum (δ)"].to_numpy() - direct["delta"]).max())
            d_t = float(np.abs(sheets["Ortak adımlar"]["Ortak adım (τ)"].to_numpy() - direct["tau"]).max())
            rec.update(charts=int(charts), sheets=list(sheets), max_abs_diff_delta_xlsx=d_x, max_abs_diff_delta_csv=d_c,
                       max_abs_diff_tau=d_t,
                       status="PASS" if max(d_x, d_c, d_t) < 1e-8 and charts >= 4 and "Kişiler" in sheets else "FAIL")
            page.screenshot(path=str(outdir / "RSM.png"), full_page=True); page.close()
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return [rec]


def flow_dif(browser, outdir, log):
    from core.dif_classical import dif_screen
    from scipy.special import expit
    rng = np.random.default_rng(9); n = 800
    g = rng.integers(0, 2, n); th = rng.standard_normal(n)
    b = np.tile(np.linspace(-1, 1, 10), (n, 1)); b[g == 1, 2] += .8
    x = (rng.random((n, 10)) < expit(th[:, None] - b)).astype(int)
    data = pd.DataFrame(x, columns=[f"M{j + 1}" for j in range(10)]); data.insert(0, "grup", np.where(g, "B", "A"))
    csv = outdir / "dif_binary.csv"; data.to_csv(csv, index=False)
    out = []
    for method, label in (("MH", "Mantel–Haenszel / Mantel"), ("LR", "Lojistik regresyon")):
        rec = {"flow": "Observed-score DIF", "model": method, "status": "FAILED"}
        try:
            with Server(log) as srv:
                page = browser.new_page(accept_downloads=True)
                upload(page, srv.port, csv)
                nav(page, "Klasik DIF Analizleri")
                page.get_by_text(label, exact=True).click(); wait_idle(page)
                page.get_by_role("button", name="▶️ DIF analizini çalıştır").click(); wait_idle(page)
                rec['panels']=verify_result_panels(page,outdir/f'{method}_panel_dom.html')
                # Streamlit can retain a hidden Plotly node from a previous rerun.
                # Require a genuinely visible chart, not merely the first DOM match.
                reopen_result_panels(page)
                page.locator("[data-testid=stPlotlyChart]:visible").first.wait_for(timeout=60_000)
                path = download(page, "DIF tablosu — CSV", outdir / f"dif_{method}")
                xpath = download(page, "DIF tablosu — XLSX", outdir / f"dif_{method}")
                got = pd.read_csv(path); gx = pd.read_excel(xpath, sheet_name="DIF")
                ref, _ = dif_screen(data.iloc[:, 1:], data["grup"], "A", "B", method=method)
                diff = float(np.nanmax(np.abs(got["p"].to_numpy() - ref["p"].to_numpy())))
                diffx = float(np.nanmax(np.abs(gx["p"].to_numpy() - ref["p"].to_numpy())))
                flagged = got.loc[got["DIF (düzeltilmiş p < alpha)"], "Madde"].tolist()
                rec.update(max_abs_diff_p_csv=diff, max_abs_diff_p_xlsx=diffx, flagged=flagged,
                           status="PASS" if max(diff, diffx) < 1e-10 and "M3" in flagged else "FAIL")
                page.screenshot(path=str(outdir / f"DIF_{method}.png"), full_page=True); page.close()
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        out.append(rec)
    return out


def run(output):
    from playwright.sync_api import sync_playwright
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    records = []
    with open(output / "runtime.log", "w") as log, sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        try:
            for flow in (flow_rsm, flow_dif, flow_polytomous):
                records += flow(browser, output, log)
        finally:
            browser.close()
    report = {"browser": "Playwright Chromium (headless, real Streamlit server)",
              "status": "PASS" if records and all(r["status"] == "PASS" for r in records) else "FAIL",
              "runs": records}
    (output / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(ap.parse_args().output), ensure_ascii=False, indent=1))
