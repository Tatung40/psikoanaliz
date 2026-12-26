from pathlib import Path
import re
from streamlit.testing.v1 import AppTest
app=AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),default_timeout=300);app.session_state["_presentation_locale"]="en";app.run()
T=re.compile(r"[çğışöüÇĞİŞÖÜ]")
for kind in ("markdown","caption","title","header","subheader","info","warning","button","expander","tabs","radio","selectbox"):
  for e in getattr(app,kind):
    v=getattr(e,"value",None) if kind in("markdown","caption","title","header","subheader","info","warning") else getattr(e,"label","")
    for l in str(v).split("\n"):
      if T.search(re.sub(r"Aydın|Türkçe|Kişi_",'',l)):print(kind,"|",l.strip()[:160])
