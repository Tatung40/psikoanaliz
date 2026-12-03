"""Real Chromium first-click nondefault person scoring, actual calibration and replay."""
import io,json,os,re,subprocess,sys,tempfile,traceback,zipfile
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from validation.browser_e2e_polytomous_dif import Server,upload,nav,wait_idle,download
from validation.browser_binary_methods_integration import pick,settle
from tests.binary_methods_frozen import archived
from playwright.sync_api import sync_playwright
from docx import Document
out=Path("validation-output/chromium-live");out.mkdir(parents=True,exist_ok=True)
data,_=archived("2PL");source=out/"data.csv";data.to_csv(source,index=False)
calls=out/"calibrations.jsonl";result={"status":"FAIL"}
bootstrap="""import functools,json
import mirt
real=mirt.fit_mirt
@functools.wraps(real)
def counted(*a,**k):
    with open(COUNTS,'a') as f:f.write(json.dumps({'model':k.get('model')})+'\\n')
    return real(*a,**k)
mirt.fit_mirt=counted
from core import reproducible as R
original=R.Recorder.invoke
def invoke(self,function,args,kwargs,identity=None):
    n=len(self.errors)
    try:return original(self,function,args,kwargs,identity)
    finally:
        if len(self.errors)>n:
            print('LIVE_PRODUCER_ERROR='+json.dumps({'consumer':identity or [function.__module__,function.__name__],'errors':self.errors[n:],'types':[type(a).__module__+'.'+type(a).__name__ for a in args],'known':[id(a) in self.references for a in args]}),flush=True)
R.Recorder.invoke=invoke
"""
with tempfile.TemporaryDirectory() as boot:
    Path(boot,"sitecustomize.py").write_text(bootstrap.replace("COUNTS",repr(str(calls.resolve()))))
    previous=os.environ.get("PYTHONPATH");os.environ["PYTHONPATH"]=boot+os.pathsep+str(ROOT)
    try:
        with (out/"server.log").open("w") as log,nullcontext(SimpleNamespace(port=None)) as server,sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True)
            page=browser.new_page(accept_downloads=True,viewport=dict(width=1440,height=1000))
            try:
                page.goto("https://eserpsychometrics.streamlit.app",wait_until="domcontentloaded",timeout=90000)
                from validation.browser_e2e_polytomous_dif import wait_ready
                wait_ready(page,180000);nav(page,"Veri Yükleme")
                page.locator("input[type=file]").first.set_input_files(str(source))
                page.get_by_text("Veri Seti Önizleme ve Değişken Tanımlama").first.wait_for(timeout=60000)
                nav(page,"İki Kategorili Modeller › 2PL");settle(page)
                pick(page.get_by_role("radiogroup",name="Birey Yetenek Kestirimi",exact=True),"WLE");settle(page)
                page.get_by_role("button",name="Hesapla",exact=True).click()
                page.get_by_role("button",name="Birey yetenekleri — CSV",exact=True).wait_for(timeout=240000);settle(page)
                result["downloads"]=page.get_by_role("button").all_text_contents()
                result["alerts"]=page.locator("[data-testid=stAlert]").all_inner_texts()
                doc=Document(download(page,"2PL Akademik Rapor",out))
                assert doc.tables
                csv=download(page,"Birey yetenekleri — CSV",out)
                xlsx=download(page,"Birey yetenekleri — Excel",out)
                code=download(page,".py indir",out).read_text()
                with page.expect_download(timeout=60000) as event:page.get_by_role("button",name=re.compile(r"Veri [+] kod.*ZIP indir")).click()
                event.value.save_as(str(out/"replay.zip"))
                with zipfile.ZipFile(out/"replay.zip") as z:
                    manifest=json.loads(z.read("analysis-input.json"));z.extractall(out/"offline")
                result["deployment_commit"]=manifest["source_commit"];result["packages"]=manifest["packages"];result["manifest_errors"]=manifest["unsupported"];assert not manifest["unsupported"]
                assert sum(c["function"]=="fit_python_mirt" for c in manifest["calls"])==1
                pick(page.get_by_role("radiogroup",name="Birey Yetenek Kestirimi",exact=True),"MLE");settle(page)
                download(page,"Birey yetenekleri — CSV",out)
                assert sum(c["function"]=="fit_python_mirt" for c in manifest["calls"])==1
                replay=subprocess.run([sys.executable,"analysis.py"],cwd=out/"offline",env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=240)
                (out/"replay.stdout").write_text(replay.stdout);(out/"replay.stderr").write_text(replay.stderr)
                assert replay.returncode==0,replay.stderr[-1500:]
                result.update(status="PASS",recorded_calibrations=1,first_method="WLE",switch="MLE",word=True,script=True,csv=True,xlsx=True,zip=True,offline_replay=True)
            except Exception:
                result["error"]=traceback.format_exc();result["alerts"]=page.locator("[data-testid=stAlert]").all_inner_texts()
                page.screenshot(path=str(out/"failure.png"),full_page=True)
            finally:browser.close()
    finally:
        if previous is None:os.environ.pop("PYTHONPATH",None)
        else:os.environ["PYTHONPATH"]=previous
(out/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
print("CHROMIUM_FIRST="+json.dumps(result,ensure_ascii=False))
print("SERVER_PRODUCERS="+json.dumps([s for s in (out/"server.log").read_text().splitlines() if "LIVE_PRODUCER_ERROR=" in s]))

raise SystemExit(0 if result["status"]=="PASS" else 1)
