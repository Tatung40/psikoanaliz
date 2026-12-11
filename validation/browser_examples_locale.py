"""Chromium checks against actual app.py + read-only observer, all example families."""
import argparse,io,json,os,pathlib,re,subprocess,sys,time,traceback
from urllib.parse import quote
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from validation.browser_e2e_polytomous_dif import free_port,wait_ready
from ui.i18n import translate
from core import example_datasets as E
import pandas as pd

def run(out):
    from playwright.sync_api import sync_playwright
    out.mkdir(parents=True,exist_ok=True)
    probe=ROOT/"_locale_browser_probe.py"
    probe.write_text((ROOT/"validation/examples_locale_app.py").read_text())
    port=free_port();report={"status":"FAIL","cases":[]}
    log=open(out/"server.log","w")
    proc=subprocess.Popen([sys.executable,"-m","streamlit","run",str(probe),"--server.headless=true",
        "--server.fileWatcherType=none",f"--server.port={port}"],cwd=ROOT,
        env=dict(os.environ,EXAMPLE_APP_ROOT=str(ROOT)),stdout=log,stderr=log)
    def ready(page):
        wait_ready(page,90000)
        assert not page.locator('[data-testid="stException"]').count(),page.locator('[data-testid="stException"]').all_text_contents()
    def snapshot(page):
        box=page.locator(".st-key-locale_probe [data-testid=stCode]")
        return json.loads(box.inner_text()) if box.count() else None
    def completed_action(page,before):
        # notRunning alone can still describe the render BEFORE a browser event.
        if before is not None:
            page.wait_for_function("""previous => {
                const node=document.querySelector('.st-key-locale_probe [data-testid=stCode]');
                if (!node) return false;
                try { return JSON.parse(node.innerText).render_id !== previous; }
                catch (_) { return false; }
            }""",arg=before["render_id"],timeout=90000)
        ready(page)
    def language(page,locale):
        before=snapshot(page)
        page.get_by_role("radio",name="English" if locale=="en" else "Türkçe",exact=True).check()
        completed_action(page,before)
        assert snapshot(page)["locale"]==locale,snapshot(page)
    def capture(page,tag):
        # Capture rendered evidence before selector lookup, including collapsed expanders.
        (out/(tag+".html")).write_text(page.content(),encoding="utf-8")
        evidence={"url":page.url,"state":snapshot(page),
            "selectboxes":page.locator('[data-testid=stSelectbox]').all_text_contents(),
            "expanders":page.locator('[data-testid=stExpander] summary').evaluate_all(
                "(nodes)=>nodes.map(n=>({text:n.innerText,expanded:n.getAttribute('aria-expanded'),open:n.closest('details')?.open}))")}
        (out/(tag+".json")).write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+"\n")
        print(json.dumps({"browser_evidence":tag,**evidence},ensure_ascii=False),flush=True)
        return evidence
    def pick(page,spec,locale):
        box=page.locator('[data-testid=stSelectbox]').filter(has_text=re.compile(
            re.escape(translate("Örnek veri seti",locale)))).first
        box.wait_for(state="attached",timeout=90000)
        if not box.is_visible():
            holder=page.locator('[data-testid=stExpander]').filter(has=box).last
            holder.locator("summary").first.click()
        before=snapshot(page)
        combo=box.get_by_role("combobox")
        # Streamlit React Aria: clicking the editable input only focuses it.
        # Use the actual disclosure button (observed in CI artifact 16495549787).
        if combo.get_attribute("aria-expanded")!="true":
            disclosure=box.locator('button[aria-haspopup="listbox"]')
            if disclosure.count():
                disclosure.click()
            else:
                combo.click()
        page.get_by_role("listbox").wait_for(state="visible")
        option=page.get_by_role("option",name=translate(spec.title,locale),exact=True)
        option.click()
        completed_action(page,before)
        state=snapshot(page)
        if state:
            assert state["locale"]==locale and state["dataset"]==spec.id,state
            assert state["activation"]["canonical_id"]==spec.id and state["activation"]["dataset"]==spec.id,state
            assert state["raw"] is not None,state
        capture(page,"selected_"+str(len(report["cases"])))
        return state
    def unchanged(a,b):
        assert a is not None and b is not None
        for key in ("raw","scored","items","dataset","fit_calls","fits","numeric"):
            assert a[key]==b[key],(key,a[key],b[key])
    try:
        from urllib.request import urlopen
        deadline=time.monotonic()+60
        while True:
            try:
                urlopen(f"http://127.0.0.1:{port}/_stcore/health",timeout=1).read();break
            except OSError:
                if time.monotonic()>deadline:raise TimeoutError("Streamlit startup failed")
                time.sleep(.2)
        with sync_playwright() as p:
            browser=p.chromium.launch(args=["--no-sandbox"])
            cases=[
                ("abc","3. Puanlama & Veri Hazırlama"),("g",E.G_PAGE),("mirt",E.M_PAGE),
                ("dif","MTK: Python mirt DIF"),("factor","Boyutluluk ve Faktör Analizi"),
                ("missing",E.MISSING_PAGE),("rater",E.RATER_PAGE),("mfrm",E.MFRM_PAGE)]
            cases += [("irt","MTK: Python mirt "+m) for m in E.IRT_MODELS if m!="RSM"]
            cases += [("irt","MTK: RSM")]
            for family,route in cases:
                context=browser.new_context(accept_downloads=True);page=context.new_page()
                try:
                    page.goto(f"http://127.0.0.1:{port}/?sayfa={quote(route)}&lang=en",timeout=90000);ready(page)
                    observed=capture(page,"entry_"+str(len(report["cases"])))
                    if observed["state"]:
                        assert observed["state"]["route"]==route and observed["state"]["locale"]=="en",observed
                    choices=[d for d in E.available(route) if d.family==family and d.level==0]
                    assert choices,(family,route)
                    first=pick(page,choices[0],"en")
                    # A real second selection tests callback serialization after rerun.
                    alternatives=[d for d in E.available(route) if d.family==family and d.id!=choices[0].id]
                    if alternatives:first=pick(page,alternatives[0],"en")
                    if first:
                        language(page,"tr");unchanged(first,snapshot(page))
                        language(page,"en");unchanged(first,snapshot(page))
                    if route=="MTK: Python mirt 2PL":
                        button=page.locator(".st-key-python_mirt_start_2PL button")
                        previous=snapshot(page)
                        button.click();completed_action(page,previous);before=snapshot(page)
                        assert before["fit_calls"]==1 and before["fits"],before
                        language(page,"tr");unchanged(before,snapshot(page))
                        language(page,"en");unchanged(before,snapshot(page))
                    # Download follows the canonical id in real browser output.
                    download=page.locator('[data-testid=stDownloadButton]').filter(has_text=re.compile(
                        re.escape(translate("Örnek veriyi indir","en"))))
                    assert download.count()==1,(route,download.count())
                    if download.count()==1:
                        with page.expect_download(timeout=60000)as event:download.locator("button").click()
                        path=out/("example_"+str(len(report["cases"]))+".csv");event.value.save_as(path)
                        selected=E.registry()[first["dataset"]] if first else (alternatives[0] if alternatives else choices[0])
                        assert event.value.suggested_filename==selected.id+".csv"
                        actual=pd.read_csv(path)
                        expected=pd.read_csv(io.BytesIO(E.downloads(E.materialize(selected.id))["veri.csv"]))
                        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_exact=True)
                    report["cases"].append({"family":family,"route":route,"status":"PASS"})
                except Exception:
                    capture(page,"failure_"+str(len(report["cases"])))
                    page.screenshot(path=str(out/("failure_"+str(len(report["cases"]))+".png")),full_page=True)
                    raise
                finally:context.close()
            # Own-file upload in EN: real file input, preserve user column names/data and locale.
            context=browser.new_context();page=context.new_page()
            page.goto(f"http://127.0.0.1:{port}/?sayfa={quote('2. Veri Yükleme')}&lang=en");ready(page)
            csv=out/"own.csv";pd.DataFrame({"Ana Sayfa":[0,1,1,0],"M2":[1,0,1,0],"M3":[1,1,0,0]}).to_csv(csv,index=False)
            previous=snapshot(page)
            page.locator("input[type=file]").first.set_input_files(str(csv));completed_action(page,previous)
            before=snapshot(page);assert before["locale"]=="en" and before["dataset"] is None and before["raw"]
            language(page,"tr");unchanged(before,snapshot(page))
            language(page,"en");unchanged(before,snapshot(page))
            context.close();browser.close()
        assert {r["family"] for r in report["cases"]}=={d.family for d in E.registry().values()}
        report["status"]="PASS"
    except Exception:report["error"]=traceback.format_exc()
    finally:
        proc.terminate()
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:proc.kill()
        log.close();probe.unlink(missing_ok=True)
        (out/"REPORT.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return report["status"]=="PASS"
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",default="locale-browser-output")
    raise SystemExit(0 if run(pathlib.Path(ap.parse_args().output)) else 1)
