"""Exact observed-response tables and masks; no inferred intervals or refits."""
import io,json,zipfile
import pandas as pd
def exports(report,derived,responses,persons=None,identifiers=None):
 from docx import Document
 from reports.irt_b14_report import spreadsheet_frame
 x=responses.copy();ids=list(identifiers)if identifiers is not None else list(range(1,len(x)+1))
 raw=x.copy();raw.insert(0,"Birey",ids);mask=x.isna().copy();mask.insert(0,"Birey",ids)
 metadata={**report.metadata,**derived["metadata"],"Sertifika durumu":"LIMITED / observed-response numerical profile; no coverage","Kullanım durumu":"LIMITED / no inference"}
 if metadata.get("Kestirim")=="MAP":
  for field in("AIC","BIC"):
   if field in metadata:metadata[field+" (MAP noktası; betimsel)"]=metadata.pop(field)
  metadata["Klasik ML model seçimi"]="KAPALI (MAP)"
 tables={"Madde_Parametreleri":report.parameters,**derived["tables"],"Yanıtlar":raw,"Eksik_Maskesi":mask,"Model_Ozeti":pd.DataFrame([metadata])}
 if persons is not None:tables["Kisi_Yetenekleri"]=persons
 doc=Document();doc.add_heading(report.model+" — gözlenen yanıtlar",0)
 doc.add_paragraph("Eksikler atanmadı. Eğrilik belirsizliği sınırlı sayısal kanıttır; GA/p veya kapsama sertifikası değildir.")
 if metadata.get("Kestirim")=="MAP":doc.add_paragraph("MAP eğriliği posterior belirsizliğidir; ML örnekleme SH değildir.")
 for name,frame in tables.items():
  if name in("Yanıtlar","Eksik_Maskesi"):continue
  doc.add_heading(name,1);shown=frame.head(80);table=doc.add_table(rows=1,cols=len(shown.columns))
  if len(frame)>len(shown):doc.add_paragraph("İlk 80 satır gösteriliyor. Tüm satırlar CSV ve Excel dosyalarında yer alır.",style="Caption")
  for c,col in zip(table.rows[0].cells,shown.columns):c.text=str(col)
  for row in shown.itertuples(index=False):
   for c,v in zip(table.add_row().cells,row):c.text="" if pd.isna(v) else str(v)
 tables={name:spreadsheet_frame(frame) for name,frame in tables.items()}
 word=io.BytesIO();doc.save(word);book=io.BytesIO()
 with pd.ExcelWriter(book,engine="openpyxl")as w:
  for name,frame in tables.items():frame.to_excel(w,sheet_name=name[:31],index=False)
 payload=io.BytesIO()
 with zipfile.ZipFile(payload,"w",zipfile.ZIP_DEFLATED)as z:
  z.writestr("rapor.docx",word.getvalue());z.writestr("sonuclar.xlsx",book.getvalue())
  for name,frame in tables.items():z.writestr(name+".csv",frame.to_csv(index=False).encode("utf-8-sig"))
  z.writestr("manifest.json",json.dumps(metadata,ensure_ascii=False,default=str))
 return dict(docx=word.getvalue(),xlsx=book.getvalue(),zip=payload.getvalue())
