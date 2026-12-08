"""Actual amended binary qualified tables in Word/CSV/XLSX/ZIP; no calibration or private publishing."""
import io,json,zipfile
import pandas as pd
def exports(derived,*,recorder=None):
 from docx import Document
 doc=Document();doc.add_heading("İkili 1PL/2PL — kayıtlı kapsamda düzeltilmiş kanıtlı madde aralıkları",0)
 for warning in derived["warnings"]:doc.add_paragraph(warning)
 from reports.irt_b14_report import safe_frame
 frames={n:safe_frame(f)for n,f in{**derived["tables"],"Kapsam":pd.DataFrame([derived["metadata"]])}.items()}
 for name,frame in frames.items():
  doc.add_heading(name,1);table=doc.add_table(rows=1,cols=len(frame.columns))
  for cell,col in zip(table.rows[0].cells,frame.columns):cell.text=str(col)
  for row in frame.itertuples(index=False):
   for cell,value in zip(table.add_row().cells,row):cell.text=str(value)
 word=io.BytesIO();doc.save(word);book=io.BytesIO()
 with pd.ExcelWriter(book,engine="openpyxl")as writer:
  for name,frame in frames.items():frame.to_excel(writer,sheet_name=name[:31],index=False)
 recipe=None;manifest=None
 if recorder is not None:
  from ui.reproducible_capture import replay_manifest,python_code,bundle
  manifest=replay_manifest(recorder);code=python_code(manifest)
  if code is not None:recipe=bundle(manifest,code)
 out=io.BytesIO()
 with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED)as z:
  z.writestr("Ikili_GA.docx",word.getvalue());z.writestr("Ikili_GA.xlsx",book.getvalue())
  for name,frame in frames.items():z.writestr(name+".csv",frame.to_csv(index=False).encode("utf-8-sig"))
  z.writestr("KAPSAM.json",json.dumps(derived["metadata"],ensure_ascii=False,default=str))
  if recipe is not None:
   with zipfile.ZipFile(io.BytesIO(recipe))as r:
    for name in r.namelist():z.writestr(name,r.read(name))
 return dict(docx=word.getvalue(),xlsx=book.getvalue(),zip=out.getvalue(),recipe=recipe,manifest=manifest)
