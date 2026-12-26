// Start page.py on localhost:18763. RUNFOLDER must be an empty evidence folder.
const { chromium } = require('playwright')
async function check(p) {
 p.setDefaultTimeout(60000)
 for(const m of ['GRM','3PL']){
 await p.goto('http://127.0.0.1:18763/?model='+m+'&lang=en');
 const btn=p.locator('.st-key-python_mirt_start_'+m+' button')
 await btn.waitFor()
 if(m=='3PL')await p.locator('.st-key-python_mirt_estimation_3PL label').filter({hasText:/^ML$/}).click()
 let check=p.locator('.st-key-natural_space_'+m+' label')
 await check.waitFor()
 if(await check.locator('input').isChecked())throw Error("opt-in default")
 if(m=='3PL'){await check.click();await p.waitForFunction(()=>document.body.innerText.includes('3PL')&&document.querySelector('.st-key-natural_space_3PL input').checked);await p.waitForTimeout(1250)}
 await btn.click()
 let zip=p.locator('.st-key-masked_export_zip_'+m+' button')
 try{
 await zip.waitFor({timeout:70000});
 for(const lang of ['en','tr']){
 if(lang=='tr'){await p.locator('label').filter({has:p.getByRole('radio',{name:'Türkçe'})}).click();await p.waitForFunction(()=>document.documentElement.innerText.includes("Madde sütunları"));await zip.filter({hasText:'Gözlenen yanıt raporu'}).waitFor()}
 await p.waitForFunction(()=>document.querySelector('[data-testid=stApp]')?.getAttribute('data-test-script-state')==='notRunning')
 console.log(m,lang,(await p.locator("body").innerText()).slice(-600))
 for(const ext of ['docx','xlsx','zip','csv']){
 const el=ext=='csv'?p.locator('.st-key-precision_items_'+m+' button'):p.locator('.st-key-masked_export_'+ext+'_'+m+' button')
 const [dl]=await Promise.all([p.waitForEvent('download'),el.click()])
 await dl.saveAs(process.env.RUNFOLDER+'/verified-'+m+'-'+lang+'.'+ext)
 }
 }
 }catch(e){throw e}
}
}
;(async () => {
 const b = await chromium.launch({headless:true, channel:process.env.BROWSER_CHANNEL||undefined})
 try { await check(await b.newPage({acceptDownloads:true})) }
 finally { await b.close() }
})()
