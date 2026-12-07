"""Actual output exports, never item estimation."""
import io,json,zipfile
import pandas as pd
def exports(result,context=None,recipe=None):
 import matplotlib;matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 from docx import Document
 curves=result["tables"]["Kategori olasılıkları"];context=context or curves.Bağlam.iloc[0];q=curves[curves.Bağlam==context]
 fig,ax=plt.subplots(figsize=(6,4))
 for k in range(4):ax.plot(q.theta,q["P"+str(k)],label="Kategori "+str(k))
 ax.set(xlabel="θ",ylabel="Olasılık",ylim=(0,1));ax.legend();fig.tight_layout();image=io.BytesIO();fig.savefig(image,format="png",dpi=150);plt.close(fig)
 files={name+".csv":t.to_csv(index=False).encode("utf-8-sig")for name,t in result["tables"].items()};book=io.BytesIO()
 with pd.ExcelWriter(book,engine="openpyxl")as w:
  for name,t in result["tables"].items():t.to_excel(w,sheet_name=name[:31],index=False)
 files["mml_sonuclari.xlsx"]=book.getvalue();doc=Document();doc.add_heading("Çok yüzeyli normal MML sonuçları",0)
 for warning in result["warnings"]:doc.add_paragraph(warning)
 for name,t in result["tables"].items():
  if name=="Kategori olasılıkları":continue
  doc.add_heading(name,1);out=doc.add_table(rows=1,cols=len(t.columns))
  for c,label in zip(out.rows[0].cells,t.columns):c.text=str(label)
  for row in t.itertuples(index=False,name=None):
   for c,v in zip(out.add_row().cells,row):c.text=str(v)
 doc.add_heading("Kategori olasılıkları",1);doc.add_paragraph(context);doc.add_picture(io.BytesIO(image.getvalue()));doc.add_paragraph("Bütün bağlamların olasılık tablosu CSV/Excel dosyalarındadır.")
 b=io.BytesIO();doc.save(b);files["mml_raporu.docx"]=b.getvalue();files["kategori_olasiliklari.png"]=image.getvalue()
 files["manifest.json"]=json.dumps(dict(metadata=result["metadata"],warnings=result["warnings"],technical=result["technical"],reproducible=bool(recipe)),ensure_ascii=False,indent=2,default=str).encode()
 if recipe:
  with zipfile.ZipFile(io.BytesIO(recipe))as z:
   for name in z.namelist():files["reproducible/"+name]=z.read(name)
 out=io.BytesIO()
 with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED)as z:
  for name,value in files.items():z.writestr(name,value)
 return dict(files=files,zip=out.getvalue(),png=image.getvalue())
