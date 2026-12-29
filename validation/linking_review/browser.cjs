const {chromium}=require("playwright");
const fs=require('node:fs'), assert=require('node:assert/strict');
(async()=>{const browser=await chromium.launch({executablePath:process.env.CHROME_BIN || undefined,headless:true});
try{
const url=process.env.TEST_URL || "http://127.0.0.1:8501/", link="Test Eşitleme: MTK Bağlantılama", score="Test Eşitleme: MTK Puan Eşitleme", ctt="Test Eşitleme: KTK";
async function go(page,lang="tr",width=1366){
let p=await browser.newPage({viewport:{width,height:950}});
p.setDefaultTimeout(55000);p.on('pageerror',e=>console.error(e.message));
await p.goto(url+"?lang="+lang+"&sayfa="+encodeURIComponent(page));
return p}
const by=(p,key)=>p.locator(".st-key-eq_"+key), dump=async p=>console.log((await p.locator('body').innerText()).slice(-1700))

const wait=async(p,key)=>by(p,key).first().waitFor(),click=async(p,key)=>by(p,key).locator('button').click();
const choose=async(p,tag,i)=>by(p,'source_'+tag).getByText(i?/Use an example dataset|Örnek veri seti kullan/:/Upload my own data|Kendi verimi yükle/).click()
const result=p=>p.locator('[class*="st-key-eq_dl_"][class*="_zip"] button').first()
async function save(p,key,prefix){
 const node=p.locator('[class*="st-key-eq_dl_"][class*="_'+key+'"] button').first();
 const a=p.waitForEvent("download");await node.click();const d=await a;await d.saveAs(prefix+"."+key)
}
const clean=async p=>{const body=await p.locator("body").innerText();
 assert(!/fixture|Bağlantılama|Person parameters|Birey Parametreleri|Traceback|WITHHELD|CERTIFIED|NRM:|⁽²⁾|\(2\)\s*\n/i.test(body),body.slice(-1500));
 assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
 const captions=await p.locator('[data-testid="stMain"] details summary').allInnerTexts();
 assert.equal(new Set(captions).size,captions.length);
 return captions.length}
const p=await go(link,'tr')
try{
 await wait(p,'source_irt_False');assert.equal(await by(p,'irt_run_False').count(),0);
 await choose(p,'irt_False',1);await click(p,'irt_run_False');await result(p).waitFor();await p.locator('.st-key-repro_zip button').waitFor()
 console.log('TR',await clean(p));
 for(const ext of ['csv','xlsx','docx','png','manifest','zip'])await save(p,ext,'tr')
 const dl=async (k,file)=>{let a=p.waitForEvent('download');await p.locator('.st-key-'+k+' button').click();await(await a).saveAs(file)}
 await dl('repro_py','tr.py');await dl('repro_zip','tr-offline.zip')
 await click(p,'irt_run_False');await save(p,'zip','repeat')
 assert(fs.readFileSync('repeat.zip').equals(fs.readFileSync('tr.zip')))
 const box=by(p,'irt_method_False_3PL');await box.getByRole("combobox").click()
 await p.keyboard.press('ArrowDown');await p.keyboard.press('Enter')
 await result(p).waitFor({state:'detached'});await p.locator('.st-key-repro_zip').waitFor({state:'detached'})
 await click(p,'model_False_4PL');await wait(p,'irt_method_False_4PL')
 assert.equal(await result(p).count(),0)
 await choose(p,'irt_False',0)
 const file=p.locator('input[type=file]').last()
 await file.setInputFiles({name:'invalid.csv',mimeType:'text/csv',buffer:Buffer.from('form,item,a,b,c\nX,1,1,3,0\nY,1,1,3,0\n')})
 await p.getByText(/Analiz reddedildi/).first().waitFor();assert.equal(await by(p,'irt_run_False').count(),0)
 await file.setInputFiles(require('node:path').join(__dirname,'../../examples/equating/4PL.csv'))
 await click(p,'irt_run_False');await result(p).waitFor();console.log('upload',await clean(p))
 await save(p,'manifest','upload')
 const other=await go(score,'en',390)
 try{
 await wait(other,'source_irt_True');assert.equal(await result(other).count(),0)
 await click(other,'model_True_4PL');await choose(other,'irt_True',1)
 await wait(other,'irt_method_True_4PL');await click(other,'irt_run_True');await result(other).waitFor()
 console.log("EN 390",await clean(other))
 assert((await other.locator('body').innerText()).includes('True-score equating'))
 for(const ext of ['csv','xlsx','docx','png','manifest','zip'])await save(other,ext,'en')
 }catch(e){await dump(other);throw e}
} catch(e){await dump(p);throw e}

}finally{await browser.close()}})().catch(e=>{console.error(e); process.exitCode=1})
