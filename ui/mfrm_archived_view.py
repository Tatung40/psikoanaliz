"""Explicit existing four-facet example point; ordinary TAM analysis remains the default."""
import io,json,zipfile
from pathlib import Path
import pandas as pd
import streamlit as st
from core import mfrm_archived
ROOT=Path(__file__).resolve().parents[1]
def exports(packet):
 from docx import Document
 files={name+".csv":t.to_csv(index=True).encode("utf-8-sig")for name,t in packet["tables"].items()}
 buf=io.BytesIO()
 with pd.ExcelWriter(buf)as writer:
  for name,t in packet["tables"].items():t.to_excel(writer,sheet_name=name[:31],index=True)
 files["mfrm_archived.xlsx"]=buf.getvalue()
 from ui.dimensionality_localfit_view import _png_lines
 q=packet["tables"]["Category_probabilities"];first=q.iloc[0];q=q[(q["item"]==first["item"])&(q["rater"]==first["rater"])&(q["task"]==first["task"])]
 files["category_probabilities.png"]=_png_lines(sorted(q.theta.unique()),{str(k):g.probability.to_numpy()for k,g in q.groupby("category")},"Kategori olasılıkları","θ","Olasılık")
 doc=Document();doc.add_heading("Dört yüzeyli mevcut örnek çıktıları",0)
 for note in packet["metadata"]["notes"]:doc.add_paragraph(note)
 for name,t in packet["tables"].items():
  doc.add_heading(name,1)
  if len(t)>60:doc.add_paragraph("İlk 60 satır; tüm satırlar CSV/XLSX dosyalarındadır.")
  shown=t.head(60)if len(t)>60 else t
  tab=doc.add_table(rows=1,cols=len(shown.columns)+1)
  for j,c in enumerate(["index",*shown.columns]):tab.rows[0].cells[j].text=str(c)
  for index,row in shown.iterrows():
   cells=tab.add_row().cells
   for j,v in enumerate([index,*row]):cells[j].text=str(v)
 doc.add_picture(io.BytesIO(files["category_probabilities.png"]))
 b=io.BytesIO();doc.save(b);files["mfrm_archived.docx"]=b.getvalue()
 files["scope.json"]=json.dumps(packet["metadata"],ensure_ascii=False,indent=2).encode()
 z=io.BytesIO()
 with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED)as archive:
  for name,data in files.items():archive.writestr(name,data)
 files["mfrm_archived.zip"]=z.getvalue()
 return files
def render():
 if not st.checkbox("Mevcut dört yüzeyli örneğin doğrulanmış nokta çıktılarını göster",value=False,key="mfrm_archived_mode"):return False
 st.warning("Bu seçenek yalnız mevcut örneğin önceden kestirilmiş parametrelerini kullanır. Yeni veri kalibrasyonu, güven aralığı veya etkileşim sonucu üretmez.")
 show=st.checkbox("Örnek birey kimliklerini göster",value=False,key="mfrm_archived_ids")
 key=(show,mfrm_archived.fingerprint())
 if st.button("Örnek çıktıları oluştur",key="mfrm_archived_run"):
  from core.reproducible import public_call
  data=pd.read_csv(ROOT/"examples/mfrm/four_facet.csv")
  packet=public_call("core.mfrm_archived","archived_point",data,show_ids=show)
  st.session_state["mfrm_archived_result"]=(key,packet,exports(packet))
 saved=st.session_state.get("mfrm_archived_result")
 if saved and saved[0]==key:
  packet=saved[1]
  for note in packet["metadata"]["notes"]:st.warning(note)
  for name,t in packet["tables"].items():st.dataframe(t)
  files=saved[2]
  st.image(files["category_probabilities.png"])
  st.download_button("CSV indir",files["Parameters.csv"],"mfrm_parameters.csv",key="mfrm_archived_csv",on_click="ignore")
  st.download_button("XLSX indir",files["mfrm_archived.xlsx"],"mfrm_archived.xlsx",key="mfrm_archived_xlsx",on_click="ignore")
  st.download_button("Word indir",files["mfrm_archived.docx"],"mfrm_archived.docx",key="mfrm_archived_docx",on_click="ignore")
  st.download_button("ZIP indir",files["mfrm_archived.zip"],"mfrm_archived.zip",key="mfrm_archived_zip",on_click="ignore")
 return True
