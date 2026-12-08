"""Explicit population-qualified, AMENDED-evidence binary 1PL/2PL partial Wald view; never refits items."""
import hashlib
import numpy as np
import streamlit as st
from reports.irt_b14_report import safe_frame
SETTINGS=dict(max_iter=1000,tol=1e-8,n_quadpts=61)
def case_of(model,common):
 return"2PL"if model=="2PL"else"1PL_common"if common else"1PL_fixed"if model=="1PL"else None
def _registered(case,x):
 import json
 from core.binary_qualified_intervals import ROOT,ASSETS
 if case is None:return False
 c=json.loads((ROOT/ASSETS[2]).read_text())["registered_profiles"][case]
 return x.shape==(c["N"],c["J"])and np.array_equal(np.isnan(x),np.random.default_rng(2026120502).random((c["N"],c["J"]))<.05)
def declaration(model,common,solver,responses):
 x=np.asarray(responses,float);case=case_of(model,common)
 if solver!=SETTINGS or not _registered(case,x):return
 from core.binary_qualified_intervals import population
 key=hashlib.sha256(x.tobytes()).hexdigest();flag="binary_registered_population_declared_"+case
 if st.session_state.get("binary_population_data_key_"+case)!=key:
  st.session_state[flag]=False;st.session_state["binary_population_data_key_"+case]=key
 with st.expander(case+" — kayıtlı popülasyon kapsamı (düzeltilmiş kanıt)",expanded=False):
  st.dataframe(population(case),hide_index=True)
  st.caption("Kapsam bu madde sırasındaki kayıtlı "+case+" popülasyonu, birbirinden bağımsız N(0,1) kişiler ve kayıtlı %5 yanıttan bağımsız maske içindir; gözlenen örneklemden doğrulanamaz. Kanıt, ara sonuçlar görüldükten sonra yapılan bütçe değişikliğiyle tamamlanmıştır; bağımsız ileriye dönük doğrulama değildir.")
  st.checkbox("Verinin bu kayıtlı popülasyondan bağımsız üretildiğini beyan ediyorum",key=flag)
def render(saved,responses,item_names):
 from core.binary_qualified_intervals import profile,fingerprint,population
 out=saved["outcome"];x=np.asarray(responses,float)
 try:case=profile(out,x)
 except(ValueError,TypeError,AttributeError):return
 with st.expander(case+" "+out.estimation+" — kayıtlı popülasyonda madde aralıkları (düzeltilmiş kanıt)",expanded=False):
  st.dataframe(population(case),hide_index=True)
  if not bool(st.session_state.get("binary_registered_population_declared_"+case,False)):
   st.caption("Aralıklar yalnız kayıtlı popülasyon açıkça beyan edildiğinde gösterilir.");return
  from core.reproducible import public_call,restore_cached_producer,_ACTIVE,displayed
  current=_ACTIVE.get();key=(saved["key"],fingerprint(),hashlib.sha256(x.tobytes()).hexdigest(),tuple(item_names))
  cached=saved.get("qualified_binary_CI")
  if cached is None or cached["key"]!=key or(current is not None and not restore_cached_producer(cached["value"],cached.get("recorder"))):
   try:value=public_call("core.binary_qualified_intervals","intervals",out,x,list(item_names),population_declared=True,population_profile=case)
   except(ValueError,TypeError,KeyError,np.linalg.LinAlgError)as exc:st.warning(str(exc));return
   cached=dict(key=key,value=value,recorder=current);saved["qualified_binary_CI"]=cached
  result=cached["value"]
  for warning in result["warnings"]:st.warning(warning)
  for name in("Ikili_GA","Kanit_Gecmisi"):
   frame=result["tables"][name];displayed(frame);st.dataframe(frame,hide_index=True)
  for name in("Ikili_GA","Ikili_Ortak_Kovaryans"):
   frame=result["tables"][name];displayed(frame)
   st.download_button(name+" — CSV",safe_frame(frame).to_csv(index=False).encode("utf-8-sig"),name+".csv","text/csv",key="binary_qualified_csv_"+name,on_click="ignore")
  if cached.get("exports_key")!=key:
   from reports.binary_qualified_report import exports
   cached["exports"]=exports(result,recorder=current);cached["exports_key"]=key
  for ext,mime in(("docx","application/vnd.openxmlformats-officedocument.wordprocessingml.document"),("xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),("zip","application/zip")):
   st.download_button("İkili kapsam raporu — "+ext.upper(),cached["exports"][ext],"Ikili_kayitli_GA."+ext,mime,key="binary_qualified_"+ext,on_click="ignore")
