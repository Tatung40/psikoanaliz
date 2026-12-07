"""Explicit population-qualified PCM interval view; changing declaration never refits items."""
import hashlib,json
import numpy as np
import streamlit as st
from reports.irt_b14_report import safe_frame
def declaration(responses):
 from core.pcm_qualified_intervals import population
 x=np.asarray(responses,float)
 if x.shape!=(500,8):return
 expected=(np.arange(500)[:,None]+2*np.arange(8)[None,:])%17==0
 if np.isnan(x).any()and not np.array_equal(np.isnan(x),expected):return
 key=hashlib.sha256(x.tobytes()).hexdigest()
 if st.session_state.get("pcm_population_data_key")!=key:
  st.session_state["pcm_registered_population_declared"]=False;st.session_state["pcm_population_data_key"]=key
 with st.expander("PCM — kayıtlı popülasyon kapsamı",expanded=False):
  st.dataframe(population(),hide_index=True)
  st.caption("Kapsam bu madde sırasındaki PCM popülasyonu ve birbirinden bağımsız N(0,1) kişiler içindir; gözlenen örneklemden doğrulanamaz.")
  st.checkbox("Verinin bu kayıtlı popülasyondan bağımsız üretildiğini beyan ediyorum",key="pcm_registered_population_declared")
def render(saved,responses,item_names):
 from core.pcm_qualified_intervals import profile,population,fingerprint
 out=saved["outcome"];x=np.asarray(responses,float)
 try:profile(out,x)
 except(ValueError,TypeError,AttributeError):return
 with st.expander("PCM — kayıtlı popülasyonda madde-adım aralıkları",expanded=False):
  st.dataframe(population(),hide_index=True)
  st.caption("Kapsam: bu madde sırasındaki sabit eğimli PCM popülasyonu; birbirinden bağımsız N(0,1) kişiler. Bu varsayım gözlenen yanıtlardan doğrulanamaz.")
  declared=bool(st.session_state.get("pcm_registered_population_declared",False))
  if not declared:return
  from core.reproducible import public_call,restore_cached_producer,_ACTIVE,displayed
  current=_ACTIVE.get();key=(saved["key"],fingerprint(),hashlib.sha256(x.tobytes()).hexdigest(),tuple(item_names))
  cached=saved.get("qualified_PCM_CI")
  if cached is None or cached["key"]!=key or(current is not None and not restore_cached_producer(cached["value"],cached.get("recorder"))):
   try:value=public_call("core.pcm_qualified_intervals","intervals",out,x,list(item_names),population_declared=True)
   except(ValueError,TypeError,KeyError,np.linalg.LinAlgError)as exc:st.warning(str(exc));return
   cached=dict(key=key,value=value,recorder=current);saved["qualified_PCM_CI"]=cached
  result=cached["value"]
  for warning in result["warnings"]:st.warning(warning)
  table=result["tables"]["PCM_Adim_GA"];displayed(table);st.dataframe(table,hide_index=True)
  for name in("PCM_Adim_GA","PCM_Ortak_Kovaryans"):
   frame=result["tables"][name];displayed(frame)
   st.download_button(name+" — CSV",safe_frame(frame).to_csv(index=False).encode("utf-8-sig"),name+".csv","text/csv",key="pcm_qualified_csv_"+name,on_click="ignore")
  if cached.get("exports_key")!=key:
   from reports.pcm_qualified_report import exports
   cached["exports"]=exports(result,recorder=current);cached["exports_key"]=key
  for ext,mime in(("docx","application/vnd.openxmlformats-officedocument.wordprocessingml.document"),("xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),("zip","application/zip")):
   st.download_button("PCM kapsam raporu — "+ext.upper(),cached["exports"][ext],"PCM_kayitli_GA."+ext,mime,key="pcm_qualified_"+ext,on_click="ignore")
