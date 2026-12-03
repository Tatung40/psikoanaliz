"""Real Chromium RSM first-click MAP, method switching and actual exports."""
import argparse,io,json,re,time,zipfile
from pathlib import Path
import pandas as pd
from validation.browser_e2e_polytomous_dif import Server,upload,nav,wait_idle,wait_ready,download,reopen_result_panels
ROOT=Path(__file__).resolve().parents[2]


def complete_rerun(page, action, timeout=60_000):
 """Observe the actual run lifecycle; absence of a spinner alone is not a barrier."""
 wait_ready(page)
 page.evaluate("""() => {
   const app=document.querySelector('[data-testid="stApp"]');
   if(!app)throw new Error('Streamlit app is not mounted');
   window.__rsmObserver?.disconnect();
   window.__rsmRunCompleted=false;
   let started=false;
   const observer=new MutationObserver(() => {
     const state=app.getAttribute('data-test-script-state');
     if(state && state!=='notRunning')started=true;
     if(started && state==='notRunning'){
       window.__rsmRunCompleted=true;observer.disconnect();
     }
   });
   observer.observe(app,{attributes:true,attributeFilter:['data-test-script-state']});
   window.__rsmObserver=observer;
 }""")
 action()
 page.wait_for_function("() => window.__rsmRunCompleted === true",timeout=timeout)
 wait_ready(page)

def run(out):
 from playwright.sync_api import sync_playwright
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 proof=json.loads((ROOT/"validation/global_output_batch2/RSM_EVIDENCE.json").read_text())
 data=out/"rsm.csv";data.write_text(proof["files"]["data.csv"])
 started=time.monotonic();result={}
 with (out/"streamlit.log").open("w")as log,Server(log)as server,sync_playwright()as p:
  browser=p.chromium.launch(headless=True);page=browser.new_page(accept_downloads=True)
  try:
   upload(page,server.port,data);nav(page,"Çok Kategorili Modeller › RSM");wait_ready(page)
   complete_rerun(page,lambda:page.locator('[data-testid="stRadio"]').filter(has_text="Birey Yetenek Kestirimi").get_by_text("MAP",exact=True).click())
   assert page.get_by_role("checkbox",name="RSM ile PCM'yi iç içe olabilirlik oranı testiyle karşılaştır").is_checked()
   complete_rerun(page,lambda:page.get_by_text("RSM ile PCM'yi iç içe olabilirlik oranı testiyle karşılaştır",exact=True).click())
   assert not page.get_by_role("checkbox",name="RSM ile PCM'yi iç içe olabilirlik oranı testiyle karşılaştır").is_checked()
   complete_rerun(page,lambda:page.get_by_role("button",name="▶️ RSM analizini başlat").click(),timeout=180_000)
   page.get_by_role("button",name="RSM Akademik Rapor",exact=True).wait_for(timeout=60_000)
   for method in("MAP","MLE","EAPsum"):
    if method!="MAP":
     page.get_by_role("tab",name="⚙️ Model ve Ayarlar",exact=True).click()
     complete_rerun(page,lambda:page.locator('[data-testid="stRadio"]').filter(has_text="Birey Yetenek Kestirimi").get_by_text(method,exact=True).click())
     assert page.get_by_role("radio",name=method,exact=True).is_checked()
    page.get_by_role("tab",name="📦 İndirme",exact=True).click()
    csv=download(page,"CSV — kişi yetenekleri",out/method)
    xlsx=download(page,"XLSX — tüm RSM tabloları",out/method)
    doc=download(page,"RSM Akademik Rapor",out/method)
    script=download(page,".py indir",out/method)
    zip_path=download(page,"Veri + kod + mevcut motor — ZIP indir",out/method)
    table=pd.read_csv(csv);excel=pd.read_excel(xlsx,sheet_name="Kişiler")
    pd.testing.assert_frame_equal(table,excel,check_dtype=False,rtol=1e-12,atol=1e-12)
    print("B2_EXPORT_AUDIT="+json.dumps(dict(requested_method=method,rows=len(table),CSV_methods=sorted(set(table["Yöntem"]))),ensure_ascii=False),flush=True)
    assert len(table)==300 and set(table["Yöntem"])=={method}
    with zipfile.ZipFile(doc)as z:
     text=z.read("word/document.xml").decode()
     assert method in text and "Yetenek"in text
    with zipfile.ZipFile(zip_path)as z:
     files=z.namelist()
     manifests=[n for n in files if n=="analysis-input.json"]
     assert manifests,files
     manifest=json.loads(z.read(manifests[0]))
     assert not manifest["unsupported"]
     assert sum(c["module"]=="core.irt_rsm"and c["function"]=="fit"for c in manifest["calls"])==1
     assert any(c["module"]=="core.irt_rsm_person_methods"and c["function"]=="person_scores"for c in manifest["calls"])
     assert "runtime/validation/global_output_batch2/RSM_EVIDENCE.json"in files
    assert "person_scores"in script.read_text()
    result[method]={"rows":len(table),"CSV_XLSX":True,"DOCX":True,"script":True,"ZIP":True,"recorded_item_calibrations":1}
   assert not page.locator('[data-testid="stException"]').count()
  finally:browser.close()
 result.update(seconds=time.monotonic()-started,scientific_item_calibrations=0,Monte_Carlo=0)
 (out/"REPORT.json").write_text(json.dumps(result,indent=2))
 print("B2_BROWSER="+json.dumps(result))
 return result
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("out");run(p.parse_args().out)
