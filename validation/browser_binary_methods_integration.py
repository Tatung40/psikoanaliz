"""Actual app Chromium integration with immutable archived native fit dependencies.

This is an export/cache/routing check, not a calibration or scientific comparison.
"""
import argparse,io,json,os,re,sys,tempfile,traceback,zipfile
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from validation.browser_e2e_polytomous_dif import Server,upload,nav,wait_idle,download
from tests.binary_methods_frozen import archived,install_cache

def settle(page,quiet=4):
    """Streamlit shows its running widget after a delay; require several idle polls in a row."""
    seen=0
    while seen<quiet:
        wait_idle(page);page.wait_for_timeout(500)
        seen=seen+1 if page.locator("[data-testid=stStatusWidget]").count()==0 else 0

def pick(group,name):
    """Click the visible Streamlit radio label; the hidden input is overlaid by its label."""
    label=group.locator("label").filter(has=group.page.get_by_text(name,exact=True)).first
    label.scroll_into_view_if_needed();label.click()
    from playwright.sync_api import expect
    expect(group.get_by_role("radio",name=name,exact=True)).to_be_checked()

def run(out):
    from playwright.sync_api import sync_playwright,expect
    from core.irt_binary_methods import person_scores
    from docx import Document
    out.mkdir(parents=True,exist_ok=True)
    data,frozen=archived("2PL")
    source=out/"archived_2pl_data.csv";data.to_csv(source,index=False)
    calls=out/"fit-cache-lookups.jsonl"
    result=dict(status="FAIL",scientific_calibrations=0,monte_carlo=0,methods=[])
    old_path=os.environ.get("PYTHONPATH")
    with tempfile.TemporaryDirectory()as boot:
        Path(boot,"sitecustomize.py").write_text("from tests.binary_methods_frozen import install_cache\ninstall_cache("+repr(str(calls.resolve()))+")\n")
        os.environ["PYTHONPATH"]=boot+os.pathsep+str(ROOT)
        try:
            with (out/"server.log").open("w")as log,Server(log)as server,sync_playwright()as pw:
                browser=pw.chromium.launch(headless=True)
                page=browser.new_page(accept_downloads=True,viewport=dict(width=1440,height=1000))
                try:
                    upload(page,server.port,source);nav(page,"İki Kategorili Modeller › 2PL");wait_idle(page)
                    expect(page.get_by_role("radio",name="ML",exact=True)).to_be_checked()
                    expect(page.get_by_role("radio",name="EAP",exact=True)).to_be_checked()
                    pick(page.get_by_role("radiogroup",name="Birey Yetenek Kestirimi",exact=True),"WLE");settle(page)
                    selected_method="WLE"
                    page.get_by_role("button",name="Hesapla",exact=True).click()
                    page.get_by_role("button",name="Birey yetenekleri — CSV",exact=True).wait_for(timeout=180000);wait_idle(page)
                    before=download(page,"Madde parametreleri — CSV",out).read_bytes()
                    assert len(calls.read_text().splitlines())==1
                    for method in ("EAP","MAP","MLE","WLE","EAPsum","WLE"):
                        wait_idle(page)
                        group=page.get_by_role("radiogroup",name="Birey Yetenek Kestirimi",exact=True)
                        if method!=selected_method:
                            pick(group,method)
                            if method!="EAP":
                                page.get_by_role("heading",name=re.compile(r"^Birey Yetenek Kestirimleri(?: \(θ\))? — "+re.escape(method)+"$")).wait_for(timeout=180000)
                            settle(page)
                            selected_method=method
                        people=pd.read_csv(download(page,"Birey yetenekleri — CSV",out))
                        expected=person_scores(frozen,data.to_numpy(),method=method)
                        assert len(people)==len(data) and people.Birey.tolist()==expected.Birey.tolist()
                        for column in ("Yetenek (θ)","SH (θ)"):
                            np.testing.assert_allclose(people[column],expected[column],rtol=1e-12,atol=1e-12,equal_nan=True)
                        sheet=pd.read_excel(download(page,"Birey yetenekleri — Excel",out))
                        pd.testing.assert_frame_equal(sheet,people,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
                        assert download(page,"Madde parametreleri — CSV",out).read_bytes()==before
                        assert len(calls.read_text().splitlines())==1,"Person switch called item estimation"
                        with zipfile.ZipFile(download(page,"ZIP — rapor paketi",out))as report_zip:
                            packed=pd.read_csv(report_zip.open("tablolar/Kisi_Yetenekleri.csv"))
                        pd.testing.assert_frame_equal(packed[["Birey","Yetenek (θ)","SH (θ)"]],
                                                      people[["Birey","Yetenek (θ)","SH (θ)"]],
                                                      check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
                        assert packed["Yöntem"].str.split().str[0].eq(method).all()
                        doc=Document(download(page,"2PL Akademik Rapor",out))
                        tables=[t for t in doc.tables if "Yöntem"in [c.text for c in t.rows[0].cells]]
                        assert tables,"Selected person table missing from DOCX"
                        assert any(t.rows[1].cells[[c.text for c in t.rows[0].cells].index("Yöntem")].text.split()[0]==method for t in tables)
                        result["methods"].append(method)
                    script=download(page,".py indir",out).read_text()
                    assert "person_scores"in script and "WLE"in script
                    with page.expect_download(timeout=60000)as event:
                        page.get_by_role("button",name=re.compile(r"Veri [+] kod.*ZIP indir")).click()
                    event.value.save_as(str(out/"replay.zip"))
                    with zipfile.ZipFile(out/"replay.zip")as archive:
                        replay_manifest=json.loads(archive.read("analysis-input.json"))
                        assert sum(c["function"]=="fit_python_mirt"for c in replay_manifest["calls"])==1
                        archive.extractall(out/"offline")
                    # Fresh Python process, extracted runtime only, one immutable native dependency.
                    import hashlib,subprocess
                    offline=out/"offline"
                    dependency=offline/"native-fit.json"
                    dependency.write_text(json.dumps(frozen.fit.to_dict(include_standard_errors=False)))
                    native_calls=offline/"native-calls.jsonl"
                    expected_hash=hashlib.sha256(data.to_numpy().astype(np.int64).tobytes()).hexdigest()
                    with tempfile.TemporaryDirectory()as replay_boot:
                        bootstrap=("import json,hashlib,sys\nimport numpy as np,mirt\nfrom mirt.results.fit_result import FitResult\n"
                            "def cached(responses,model='2PL',**kwargs):\n"
                            "    assert model=='2PL' and kwargs.get('priors') is None\n"
                            "    assert hashlib.sha256(np.asarray(responses,dtype=np.int64).tobytes()).hexdigest()=="+repr(expected_hash)+"\n"
                            "    with open("+repr(str(native_calls.resolve()))+",'a')as f:f.write('fit\\n')\n"
                            "    return FitResult.from_dict(json.load(open("+repr(str(dependency.resolve()))+")))\n"
                            "mirt.fit_mirt=cached\nassert 'core' not in sys.modules\n")
                        Path(replay_boot,"sitecustomize.py").write_text(bootstrap)
                        append=("\nassert Path(sys.modules['core.irt_python_mirt_adapter'].__file__).resolve().is_relative_to(RUNTIME.resolve())\n"
                            "scored=[r for r in results if isinstance(r,pd.DataFrame) and 'Yetenek (θ)' in r]\n"
                            "assert scored and scored[-1]['Yöntem'].eq('WLE').all()\n"
                            "scored[-1].to_csv(Path(__file__).with_name('replayed-persons.csv'),index=False,float_format='%.17g')\n")
                        (offline/"analysis.py").write_text(script+append)
                        replay=subprocess.run([sys.executable,"analysis.py"],cwd=offline,env=dict(os.environ,PYTHONPATH=replay_boot),capture_output=True,text=True,timeout=240)
                        (offline/"stdout.log").write_text(replay.stdout);(offline/"stderr.log").write_text(replay.stderr)
                        assert replay.returncode==0,replay.stderr[-2000:]
                    assert len(native_calls.read_text().splitlines())==1
                    replayed=pd.read_csv(offline/"replayed-persons.csv",float_precision="round_trip")
                    assert replayed.Birey.tolist()==people.Birey.tolist()
                    for column in ("Yetenek (θ)","SH (θ)"):
                        np.testing.assert_allclose(replayed[column],people[column],rtol=1e-12,atol=1e-12,equal_nan=True)
                    pick(page.get_by_role("radiogroup",name="Madde Parametresi Kestirimi",exact=True),"MAP");settle(page)
                    expect(page.get_by_role("button",name="Model özeti — CSV",exact=True)).to_have_count(0)
                    page.get_by_role("button",name="Hesapla",exact=True).click()
                    page.get_by_role("button",name="Birey yetenekleri — CSV",exact=True).wait_for(timeout=180000);wait_idle(page)
                    assert len(calls.read_text().splitlines())==2
                    summary=pd.read_csv(download(page,"Model özeti — CSV",out))
                    assert summary.Kestirim.iloc[0]=="MAP"
                    assert summary["Klasik ML model seçimi"].iloc[0]=="KAPALI (MAP)"
                    params=pd.read_csv(download(page,"Madde parametreleri — CSV",out))
                    e=json.loads((ROOT/"validation/binary_methods/EVIDENCE.json").read_text())
                    p=pd.read_csv(io.StringIO(e["item_map_files"]["2PL/Python_items.csv"]))
                    for name in ("a","b"):np.testing.assert_allclose(params[name],p[name],rtol=1e-12,atol=1e-12)
                    itemfit=pd.read_csv(download(page,"Madde uyumu — CSV",out))
                    assert "p_value"not in itemfit and "p_value_adjusted"not in itemfit
                    assert page.locator("[data-testid=stException]").count()==0
                    assert page.get_by_text("Kestirim yakınsadı",exact=False).count()==0
                    page.screenshot(path=str(out/"methods.png"),full_page=True)
                    result.update(status="PASS",persons=len(data),item_cache_lookups=2,no_person_switch_refit=True,
                                  word_selected_methods=True,script_replay=True,MAP_unvalidated_inference_withheld=True)
                except Exception:
                    result["alerts"]=page.locator("[data-testid=stAlert]").all_inner_texts()[-8:]
                    result["headings"]=[h for h in page.locator("h1,h2,h3").all_inner_texts() if "Birey" in h or "Yetenek" in h]
                    result["exceptions"]=page.locator("[data-testid=stException]").all_inner_texts()[:2]
                    result["dropdown"]=page.locator('[data-testid="stSelectboxVirtualDropdown"],[data-baseweb="popover"]').evaluate_all("(els)=>els.map(e=>e.outerHTML)")
                    page.screenshot(path=str(out/"failure.png"),full_page=True);raise
                finally:browser.close()
        except Exception:result["error"]=traceback.format_exc()
        finally:
            if old_path is None:os.environ.pop("PYTHONPATH",None)
            else:os.environ["PYTHONPATH"]=old_path
    (out/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))
    return result["status"]=="PASS"

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    raise SystemExit(0 if run(p.parse_args().output)else 1)
