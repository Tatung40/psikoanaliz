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
        Path(boot,"sitecustomize.py").write_text("from tests.binary_methods_frozen import install_cache\ninstall_cache("+repr(str(calls.resolve()))+")\n"+"from core import reproducible as R\nimport inspect,json\n_invoke=R.Recorder.invoke\ndef _trace(self,fn,args,kwargs,identity=None):\n    n=len(self.errors)\n    try:return _invoke(self,fn,args,kwargs,identity)\n    finally:\n        if len(self.errors)>n:\n            bound=inspect.signature(fn).bind(*args,**kwargs)\n            fields=[]\n            for name,value in bound.arguments.items():\n                row={'name':name,'type':type(value).__module__+'.'+type(value).__name__,'id':id(value),'reference':self.references.get(id(value))}\n                if hasattr(value,'fit'):\n                    row['fit']={'type':str(type(value.fit)),'id':id(value.fit),'known':id(value.fit) in self.references}\n                if hasattr(value,'model') and not isinstance(value.model,str):\n                    row['model']={'type':str(type(value.model)),'id':id(value.model),'known':id(value.model) in self.references}\n                fields.append(row)\n            print('PRODUCER_TRACE='+json.dumps({'consumer':identity or [fn.__module__,fn.__name__],'errors':self.errors[n:],'fields':fields},default=str),flush=True)\nR.Recorder.invoke=_trace\n_finish=R.finish\ndef _end():\n    rec=_finish()\n    if rec is not None:print('FINISH_TRACE='+json.dumps({'page':rec.page,'errors':rec.errors,'calls':[c['module']+'.'+c['function'] for c in rec.calls]}),flush=True)\n    return rec\nR.finish=_end\n\nimport sys,functools,mirt\n_inst=R.instrument\ndef _describe(fn):\n    d={'id':id(fn),'module':getattr(fn,'__module__',None),'wrapped':getattr(fn,'__repro_recorded__',False)}\n    gl=getattr(fn,'__globals__',{})\n    active=gl.get('_ACTIVE');busy=gl.get('_BUSY')\n    d.update(context=id(active) if active is not None else None,active_rec=id(active.get()) if active is not None and active.get() is not None else None,busy=busy.get() if busy is not None else None)\n    return d\ndef _instrument(*args,**kwargs):\n    result=_inst(*args,**kwargs)\n    v=sys.modules.get('ui.irt_python_library_view')\n    if v is not None and hasattr(v,'fit_python_mirt'):\n        print('ALIAS_TRACE='+json.dumps({'current_context':id(R._ACTIVE),'current_rec':id(R._ACTIVE.get()) if R._ACTIVE.get() is not None else None,'fit':_describe(v.fit_python_mirt),'eap':_describe(getattr(v,'binary_person_abilities',None)),'sys_context':id(sys.modules['core.reproducible']._ACTIVE)}),flush=True)\n    return result\nR.instrument=_instrument\n_cached=mirt.fit_mirt\n@functools.wraps(_cached)\ndef _library(*a,**k):\n    print('CALIBRATION_TRACE='+json.dumps({'context':id(R._ACTIVE),'active_rec':id(R._ACTIVE.get()) if R._ACTIVE.get() is not None else None,'busy':R._BUSY.get()}),flush=True)\n    return _cached(*a,**k)\nmirt.fit_mirt=_library\n")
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
                    import mirt
                    original=install_cache()
                    try:
                        namespace={"__name__":"__main__","__file__":str(out/"offline/analysis.py")}
                        argv=sys.argv;sys.argv=[str(out/"replay.py")]
                        try:exec(compile(script,str(out/"replay.py"),"exec"),namespace)
                        finally:sys.argv=argv
                        score_results=[r for r in namespace["results"]if isinstance(r,pd.DataFrame)and"Yetenek (θ)"in r]
                        assert any("Yöntem"in r and r["Yöntem"].eq("WLE").all()for r in score_results)
                    finally:mirt.fit_mirt=original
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
    print("SERVER_TRACE="+json.dumps([l for l in (out/"server.log").read_text().splitlines() if any(k in l for k in ("PRODUCER_TRACE=","FINISH_TRACE=","ALIAS_TRACE=","CALIBRATION_TRACE="))],ensure_ascii=False))
    return result["status"]=="PASS"

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    raise SystemExit(0 if run(p.parse_args().output)else 1)
