"""Explicit opt-in MML; legacy TAM stays the default."""
import hashlib,io
import numpy as np,pandas as pd,streamlit as st
from core import mfrm_native_uniform as M
from core.reproducible import public_call,_ACTIVE,restore_cached_producer
def current_result(data,person,item,rater,score,extra=()):
 cols=[person,item,rater,*extra,score]
 if len(set(cols))!=len(cols):raise ValueError("Roller farklı sütunlar olmalı.")
 x=data[cols].copy().reset_index(drop=True);ids=list(pd.unique(x[person].dropna().astype(str)));mapping={p:"Kişi_%04d"%(i+1)for i,p in enumerate(ids)}
 x[person]=x[person].map(lambda v:np.nan if pd.isna(v)else mapping[str(v)])
 key=hashlib.sha256(pd.util.hash_pandas_object(x,index=True).to_numpy().tobytes()+repr((cols,M.fingerprint())).encode()).hexdigest();cache=st.session_state.get("uniform_mfrm_result");rec=_ACTIVE.get()
 if cache is not None and cache["key"]==key and(rec is None or restore_cached_producer(cache["result"],cache.get("recorder"))):return cache
 result=public_call("core.mfrm_native_uniform","analyze",x,person,item,rater,score,extra=tuple(extra))
 cache=dict(key=key,result=result,recorder=rec,exports={});st.session_state["uniform_mfrm_result"]=cache;return cache
def render():
 if not st.checkbox("Dört yüzeyli ortak MML (sınırlı sayısal kanıt)",value=False,key="uniform_mfrm_enabled"):
  from ui.mfrm_interaction_joint_view import render as render_interaction
  return render_interaction()
 st.header("Dört yüzeyli ortak MML")
 up=st.file_uploader("Uzun biçimli puanlama verisi",type=["csv","xlsx"],key="uniform_mfrm_upload")
 if up is None:st.info("Birey, madde, puanlayıcı ve puan sütunlarıyla uzun biçimli veri yükleyin.");return True
 data=pd.read_excel(io.BytesIO(up.getvalue()))if up.name.lower().endswith("xlsx")else pd.read_csv(io.BytesIO(up.getvalue()));cols=list(data)
 def choose(label,guess,key):return st.selectbox(label,cols,index=cols.index(guess)if guess in cols else 0,key=key)
 person=choose("Birey","person_id","uniform_mfrm_person");item=choose("Madde","item_id","uniform_mfrm_item");rater=choose("Puanlayıcı","rater_id","uniform_mfrm_rater");score=choose("Puan","score","uniform_mfrm_score")
 extra=st.multiselect("Dördüncü yüzey",[c for c in cols if c not in(person,item,rater,score)],max_selections=1,key="uniform_mfrm_extra")
 if st.button("Hesapla",key="uniform_mfrm_run"):st.session_state["uniform_mfrm_requested"]=True
 if not st.session_state.get("uniform_mfrm_requested"):return True
 try:
  cache=current_result(data,person,item,rater,score,extra);result=cache["result"]
  for warning in result["warnings"]:st.warning(warning)
  for name,t in result["tables"].items():
   if name!="Kategori olasılıkları":st.markdown("**"+name+"**");st.dataframe(t,hide_index=True)
  context=st.selectbox("Olasılık grafiği bağlamı",result["tables"]["Kategori olasılıkları"].Bağlam.unique(),key="uniform_mfrm_context")
  if context not in cache["exports"]:
   from ui.reproducible_capture import replay_manifest,python_code,bundle
   from reports.mfrm_native_gh_report import exports
   active=_ACTIVE.get();recipe=None
   if active is not None:
    manifest=replay_manifest(active)
    if not manifest["unsupported"]:recipe=bundle(manifest,python_code(manifest))
   cache["exports"][context]=exports(result,context,recipe)
  out=cache["exports"][context];st.image(out["png"])
  for name,value in out["files"].items():
   if not name.startswith("reproducible/"):st.download_button(name,value,name,"application/octet-stream",key="uniform_mfrm_"+name,on_click="ignore")
  st.download_button("Tüm çıktılar ve tekrar üretim — ZIP",out["zip"],"normal_mml.zip","application/zip",key="uniform_mfrm_zip",on_click="ignore")
 except(ValueError,TypeError,KeyError,np.linalg.LinAlgError)as e:st.error(str(e))
 return True
