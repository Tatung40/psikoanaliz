"""Chromium checks against actual app.py + read-only observer, all example families."""
import argparse,io,json,os,pathlib,re,subprocess,sys,time,traceback
from urllib.parse import quote
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from validation.browser_e2e_polytomous_dif import free_port,wait_ready
from display_headings import plain
from ui.i18n import translate
from core import example_datasets as E
import pandas as pd

def run(out):
    from playwright.sync_api import expect, sync_playwright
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
    observer=".st-key-locale_probe [data-testid=stCode]"
    def snapshot(page):
        box=page.locator(observer)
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
        name="English" if locale=="en" else "Türkçe"
        radio=page.get_by_role("radio",name=name,exact=True)
        # React Aria visually clips the radio input; users click its visible label.
        label=page.locator("label").filter(has=radio)
        label.click()
        completed_action(page,before)
        assert radio.is_checked() and snapshot(page)["locale"]==locale,snapshot(page)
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
    def reveal(page,widget):
        widget.wait_for(state="attached",timeout=90000)
        if not widget.is_visible():
            holder=widget.locator("xpath=ancestor::details[1]")
            holder.locator(":scope > summary").click()
        widget.scroll_into_view_if_needed()
        # Streamlit scrolls its details element during expansion. React Aria
        # dismisses the anchored list on that scroll, before a widget rerun.
        widget.evaluate("""async el => {
            await document.fonts.ready;
            const animations = el.closest('details')?.getAnimations({subtree:true}) ?? [];
            await Promise.allSettled(animations
                .filter(a => Number.isFinite(a.effect?.getComputedTiming().endTime))
                .map(a => a.finished));
        }""")
    def pick(page,spec,locale,*,opens_missing_page=False):
        box=page.locator('[data-testid=stSelectbox]').filter(has_text=re.compile(
            re.escape(translate("Örnek veri seti",locale)))).first
        reveal(page,box)
        before=snapshot(page)
        combo=box.get_by_role("combobox")
        combo.click()
        if opens_missing_page or spec.family in ("g","gt"):
            # The upload and G-theory routes virtualize their long catalogs; use the search.
            combo.fill(translate(spec.title,locale))
        menu=page.get_by_role("listbox")
        menu.wait_for(state="visible")
        levels=("Temel","Gerçekçi","İleri") if locale=="tr" else ("Basic","Realistic","Advanced")
        # Inspect the open ARIA list, not its closed placeholder or the translation helper alone.
        if spec.family=="irt" and spec.model=="2PL" and not opens_missing_page:
            for level,(n,k) in zip(levels,((300,8),(500,12),(800,16))):
                assert menu.get_by_role("option",name=f"2PL — {level} (N={n}, k={k})",exact=True).is_visible()
            report.setdefault("open_2pl_dropdowns",{})[locale]="PASS"
        expected=translate(spec.title,locale)
        # G-theory data sets with one example per design are named by their data structure, not by a level.
        assert expected.endswith(("" if spec.family=="gt" else f" — {levels[spec.level]}")+f" (N={spec.n}, k={spec.k})"),expected
        option=menu.get_by_role("option",name=expected,exact=True)
        option.click()
        if opens_missing_page:
            heading=plain(translate("🧩 Kayıp Veri Analizi ve Atama",locale))      # pictographs are not displayed
            page.get_by_role("heading",name=heading,exact=True).wait_for(timeout=90000)
            ready(page)
            return
        completed_action(page,before)
        state=snapshot(page)
        if state:
            assert state["locale"]==locale and state["dataset"]==spec.id,state
            assert state["activation"]["canonical_id"]==spec.id and state["activation"]["dataset"]==spec.id,state
            assert state["raw"] is not None,state
        capture(page,"selected_"+str(len(report["cases"])))
        return state
    def open_options(page,key,expected,choose=None):
        widget=page.locator(f".st-key-{key} [data-testid=stSelectbox]")
        reveal(page,widget)
        combo=widget.get_by_role("combobox")
        combo.click()
        menu=page.get_by_role("listbox")
        menu.wait_for(state="visible")
        expect(menu.get_by_role("option")).to_have_text(expected)
        if choose is None:
            page.keyboard.press("Escape")
            menu.wait_for(state="hidden")
        else:
            before=snapshot(page)
            menu.get_by_role("option",name=choose,exact=True).click()
            completed_action(page,before)
            expect(combo).to_have_value(choose)

    def check_dif_center(page,locale):
        tr=locale=="tr"
        # notRunning only covers Python. Lazy widgets still replace skeletons,
        # shifting stMain and dismissing the React Aria menu on ancestor scroll.
        expect(page.get_by_test_id("stMain").get_by_test_id("stSkeleton")).to_have_count(0,timeout=30000)
        for key, source, title in (("dc_ref","Referans","Reference"),("dc_focal","Odak","Focal")):
            widget=page.locator(f".st-key-{key} [data-testid=stSelectbox]")
            expect(widget.get_by_test_id("stWidgetLabel")).to_have_text(source if tr else title)
            expect(widget.get_by_role("combobox")).to_have_value(source)
        corr="Düzeltme yok" if tr else "No correction"
        lr=["Omnibus","Tekdüze","Tekdüze olmayan"] if tr else ["Omnibus","Uniform","Nonuniform"]
        sib=["Özgün","Kesişen"] if tr else ["Original","Crossing"]
        open_options(page,"dc_correction",["Holm","Bonferroni","BH",corr],corr)
        open_options(page,"dc_lr_test",lr,lr[-1])
        open_options(page,"dc_sib_method",sib,sib[-1])
        before=snapshot(page)
        page.locator(".st-key-dc_run button").click()
        completed_action(page,before)
        result=snapshot(page)["numeric"]["dif_center_result"]
        assert result["result"]["table"],(locale,result)
        return result

    def unchanged(a,b):
        assert a is not None and b is not None
        for key in ("raw","scored","items","dataset","fit_calls","fits","numeric"):
            assert a[key]==b[key],(key,a[key],b[key])
    def check_fitted_labels(page,locale):
        pairs=(
            ("Sayısal çözücü","Numerical Solver"),
            ("Hesapla","Calculate"),
            ("Model karşılaştırması","Model Comparison"),
            ("Birey Yetenek Kestirimleri","Person Ability Estimates"),
            ("Birey Parametreleri","Person Parameters"),
            ("Test bilgi fonksiyonu","Test Information Function"),
            ("2PL Akademik Rapor","2PL Academic Report"),
        )
        expected=0 if locale=="tr" else 1
        body=page.get_by_test_id("stMain").inner_text()
        for pair in pairs:
            assert pair[expected] in body,(locale,pair[expected])
            assert pair[1-expected] not in body,(locale,pair[1-expected])
        assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth")<=1
    def check_expanded_2pl(page,locale):
        labels=(
            ("Madde parametreleri","Item parameters",'[data-testid="stDataFrame"]'),
            ("Birey Parametreleri","Person Parameters",'[data-testid="stDataFrame"]'),
            ("Model Uyum İstatistikleri","Model Fit Statistics",'[data-testid="stDataFrame"]'),
            ("Test bilgi fonksiyonu","Test Information Function",'[data-testid="stImage"], [data-testid="stPlotlyChart"]'),
        )
        for tr, en, selector in labels:
            label=tr if locale=="tr" else en
            summary=page.locator("summary").filter(has=page.get_by_text(label,exact=True))
            assert summary.count()==1,(locale,label)
            panel=summary.locator("xpath=..")
            if not panel.evaluate("el => el.open"):
                summary.click()
            panel.locator(selector).first.wait_for(state="visible",timeout=30000)
            assert panel.evaluate("el => el.open"),(locale,label)
        warning=("Bu sonuç betimsel olarak yorumlanmalıdır; çıkarımsal karar için kullanılmamalıdır."
                 if locale=="tr" else "This result should be interpreted descriptively; it should not be used for inferential decisions.")
        assert page.get_by_text(warning,exact=True).count()==0
    def check_docx(page,locale,out):
        import docx
        label="2PL Akademik Rapor" if locale=="tr" else "2PL Academic Report"
        with page.expect_download(timeout=60000) as event:
            page.get_by_role("button",name=label,exact=True).click()
        path=out/f"academic_2pl_{locale}.docx"
        event.value.save_as(path)
        doc=docx.Document(path)
        body="\n".join(p.text for p in doc.paragraphs)
        title=("Bulgular ve Yorumlar — Sayısal Rapor" if locale=="tr" else "Findings and Interpretations — Numerical Report")
        assert title in body,(locale,body[:300])
        section=("Model uyumu" if locale=="tr" else "Model fit")
        assert section in body,(locale,body[:300])
        wrong=("Findings and Interpretations — Numerical Report","item parameters") if locale=="tr" else ("Bulgular ve Yorumlar — Sayısal Rapor","Model uyumu","Academic Rapor","Tablolar")
        assert all(text not in body for text in wrong),(locale,wrong)
    def fit_2pl(page):
        button=page.locator(".st-key-python_mirt_start_2PL button")
        previous=snapshot(page)
        button.click();completed_action(page,previous)
        state=snapshot(page)
        assert state["fit_calls"]==1 and state["fits"],state
        assert state["fit_columns"]==state["items"],state
        return state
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
                ("abc","3. Puanlama & Veri Hazırlama"),("g",E.G_PAGE),("gt",E.G_PAGE),("mirt",E.M_PAGE),
                ("dif","MTK: Python mirt DIF"),("factor","Boyutluluk ve Faktör Analizi"),
                ("missing",E.MISSING_PAGE),("rater",E.RATER_PAGE),("mfrm",E.MFRM_PAGE)]
            cases += [("irt","MTK: Python mirt "+m) for m in E.IRT_MODELS if m!="RSM"]
            cases += [("irt","MTK: RSM")]
            for family,route in cases:
                context=browser.new_context(accept_downloads=True);page=context.new_page()
                try:
                    # Missing data is a real Streamlit multipage destination, not
                    # a ?sayfa route. Enter via the production example callback.
                    entry_route="2. Veri Yükleme" if route==E.MISSING_PAGE else route
                    page.goto(f"http://127.0.0.1:{port}/?sayfa={quote(entry_route)}&lang=en",timeout=90000)
                    ready(page)
                    page.locator(observer).wait_for(timeout=90000)
                    observed=capture(page,"entry_"+str(len(report["cases"])))
                    assert observed["state"]["route"]==entry_route and observed["state"]["locale"]=="en",observed
                    choices=[d for d in E.available(route) if d.family==family and d.level==0]
                    assert choices,(family,route)
                    if route==E.MISSING_PAGE:
                        pick(page,choices[0],"en",opens_missing_page=True)
                    first=pick(page,choices[0],"en")
                    # A real second selection tests callback serialization after rerun.
                    alternatives=[d for d in E.available(route) if d.family==family and d.id!=choices[0].id]
                    if alternatives:first=pick(page,alternatives[0],"en")
                    if first:
                        language(page,"tr");unchanged(first,snapshot(page))
                        language(page,"en");unchanged(first,snapshot(page))
                    if route=="MTK: Python mirt DIF":
                        open_options(page,"pmd_correction",["Benjamini–Hochberg (BH)","Holm","Bonferroni","No correction"])
                        language(page,"tr");unchanged(first,snapshot(page))
                        open_options(page,"pmd_correction",["Benjamini–Hochberg (BH)","Holm","Bonferroni","Düzeltme yok"])
                        language(page,"en");unchanged(first,snapshot(page))
                    if route=="MTK: Python mirt 2PL":
                        before=fit_2pl(page)
                        assert before["locale"]=="en",before
                        english_fit=before
                        check_fitted_labels(page,"en")
                        check_expanded_2pl(page,"en")
                        check_docx(page,"en",out)
                        language(page,"tr");unchanged(before,snapshot(page))
                        check_fitted_labels(page,"tr")
                        check_expanded_2pl(page,"tr")
                        language(page,"en");unchanged(before,snapshot(page))
                    # Download follows the canonical id in real browser output.
                    guide=page.locator('[data-testid=stExpander]').filter(has=page.get_by_text(
                        translate("Örnek Veri Setleri ve Veri Hazırlama Rehberi","en"),exact=True))
                    download=guide.locator('[data-testid=stDownloadButton]').filter(has=page.get_by_text(
                        translate("Örnek veriyi indir","en"),exact=True))
                    assert download.count()==1,(route,download.count())
                    if download.count()==1:
                        reveal(page,download)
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
            # A fresh Turkish mobile session must fit the same input independently.
            context=browser.new_context(accept_downloads=True,viewport={"width":390,"height":844},
                                        is_mobile=True,has_touch=True)
            page=context.new_page()
            route="MTK: Python mirt 2PL"
            page.goto(f"http://127.0.0.1:{port}/?sayfa={quote(route)}&lang=tr",timeout=90000)
            ready(page)
            page.locator(observer).wait_for(timeout=90000)
            pick(page,E.registry()[english_fit["dataset"]],"tr")
            turkish_fit=fit_2pl(page)
            assert turkish_fit["locale"]=="tr",turkish_fit
            unchanged(english_fit,turkish_fit)
            check_fitted_labels(page,"tr")
            check_expanded_2pl(page,"tr")
            check_docx(page,"tr",out)
            language(page,"en");unchanged(turkish_fit,snapshot(page))
            check_fitted_labels(page,"en")
            report["bilingual_2pl_presentation"]={"status":"PASS","viewports":[1280,390],"expanded_tables_and_chart":"PASS","dynamic_warning":"PASS"}
            report["turkish_2pl"]="PASS"
            context.close()
            # The pinned DIF views must accept the same IDs from localized opened menus.
            route="MTK: DIF Analiz Merkezi"
            dif_spec=next(d for d in E.available(route) if d.model=="2PL" and d.level==0)
            dif_tables={}
            for locale in ("tr","en"):
                with browser.new_context() as context:
                    page=context.new_page()
                    page.goto(f"http://127.0.0.1:{port}/?sayfa={quote(route)}&lang={locale}")
                    ready(page);page.locator(observer).wait_for(timeout=90000)
                    pick(page,dif_spec,locale)
                    dif_tables[locale]=check_dif_center(page,locale)
            assert dif_tables["tr"]==dif_tables["en"],dif_tables
            report["pinned_dif_dropdowns"]={"en":"PASS","tr":"PASS","exact_table_parity":"PASS"}
            # Own-file upload in EN: real file input, preserve user column names/data and locale.
            context=browser.new_context();page=context.new_page()
            page.goto(f"http://127.0.0.1:{port}/?sayfa={quote('2. Veri Yükleme')}&lang=en");ready(page)
            page.locator(observer).wait_for(timeout=90000)
            csv=out/"own.csv";pd.DataFrame({"Ana Sayfa":[0,1,1,0],"M2":[1,0,1,0],"M3":[1,1,0,0]}).to_csv(csv,index=False)
            previous=snapshot(page)
            page.locator("input[type=file]").first.set_input_files(str(csv));completed_action(page,previous)
            before=snapshot(page);assert before["locale"]=="en" and before["dataset"] is None and before["raw"]
            language(page,"tr");unchanged(before,snapshot(page))
            language(page,"en");unchanged(before,snapshot(page))
            report["own_file_upload"]="PASS"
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
