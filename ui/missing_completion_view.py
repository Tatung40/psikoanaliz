"""Standalone Phase-B view; existing app navigation/presentation stays untouched."""
import hashlib,json,platform
from importlib.metadata import version,PackageNotFoundError
import numpy as np
import pandas as pd
import streamlit as st
from core.missing_gaussian import analyze_gaussian
from core.missing_regression import regression_impute
from core.reproducible import displayed
from reports.missing_data_report import downloads,fingerprint
from pathlib import Path
from core import missing_gaussian as _gaussian, missing_regression as _regression, missing_imputation as _imputation
from ui.presentation import UNCERTIFIED_LABEL
MAX_ITER=1000
TOL=1e-10

def _engine_fingerprint():
 h=hashlib.sha256()
 for module in (_gaussian,_regression,_imputation):h.update(Path(module.__file__).read_bytes())
 for package in ('numpy','pandas','scipy','statsmodels'):
  try:h.update(version(package).encode())
  except PackageNotFoundError:h.update(b'MISSING')
 return h.hexdigest()

KEY='missing_completion_result'
TYPES={'Sürekli':'continuous','İkili':'binary','Sıralı':'ordinal','Nominal':'nominal'}

def _key(frame,settings):
 h=hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes())
 h.update(repr((tuple(frame.columns),tuple(map(str,frame.dtypes)))).encode())
 h.update(json.dumps(settings,sort_keys=True,ensure_ascii=False).encode())
 return h.hexdigest()

def _payload(result,analysis,settings,key):
 fit=result.get('fit') if analysis=='Little MCAR' else result
 fit=fit or {}
 warnings=list(dict.fromkeys(list(result.get('warnings',[]))+list(fit.get('warnings',[]))))
 versions={'Python':platform.python_version()}
 for package in ('numpy','pandas','scipy','statsmodels'):
  try:versions[package]=version(package)
  except PackageNotFoundError:versions[package]='NOT INSTALLED'
 meta=dict(Sürümler=versions,Analiz=analysis,Durum=result.get('status','REFUSED'),Çıkarım=result.get('p_status','WITHHELD'),
           Uyarılar=warnings,Ayarlar=settings,Veri_imzası=key,
           Bilimsel_durum='Koşullu yöntem hesabı; sayısal R karşılaştırması genel çıkarımsal sertifika değildir.',
           Tekrarlanabilirlik='Aynı girdi, değişken türleri ve ayarlar; rastgele atama/çoklu atama yok.')
 row={k:result.get(k) for k in ('status','reason')}
 tables={}
 if analysis=='Little MCAR':
  row.update({k:result.get(k) for k in ('statistic','df','p','p_status')})
  if result.get('status')!='ASYMPTOTIC' or result.get('p') is None or not np.isfinite(result['p']) or not 0<=result['p']<=1:row['p']=None
  row.update({k:fit.get(k) for k in ('n_total','n_used','all_missing_rows')})
  row.update({k:fit.get(k) for k in ('n_total','n_used','all_missing_rows')})
  meta['p_açıklaması']='Yalnız motorun sağladığı normal-model koşullu asimptotik p. MCAR kabul/kanıt kararı üretilmez.'
  if result.get('patterns'):tables['Örüntüler']=pd.DataFrame([dict(n=x['n'],Gözlenen=', '.join(x['observed'])) for x in result['patterns']])
 elif analysis=='Regresyon ataması':
  tables['Katsayılar']=result['coefficients'];tables['Tanılar']=result['diagnostics']
 else:
  row.update({k:result.get(k) for k in ('converged','iterations','loglik','n_total','n_used','all_missing_rows','imputed_cells','max_scaled_score')})
 if fit.get('converged'):
  cols=fit['columns']
  tables['Ortalamalar']=pd.DataFrame({'Değişken':cols,'Ortalama':fit['mean']})
  tables['Kovaryans']=pd.DataFrame(fit['covariance'],index=cols,columns=cols).rename_axis('Değişken').reset_index()
 if fit.get('loglik_history'):tables['Yakınsamaİzi']=pd.DataFrame({'İterasyon':range(len(fit['loglik_history'])),'Gözlenen logLik':fit['loglik_history']})
 tables={'Özet':pd.DataFrame([row]),**tables}
 data=result.get('data') if analysis=='Regresyon ataması' and result.get('status') in ('DESCRIPTIVE / SINGLE IMPUTATION','NOT NEEDED') else result.get('data') if analysis=='EM ataması' and result.get('converged') and result.get('status')=='CONVERGED' else None
 return dict(metadata=meta,tables=tables,data=data,outcome=result)

def render(df,cols,analysis,advice=None):
 if analysis not in ('Little MCAR','Regresyon ataması','EM ataması'):
  st.error('Desteklenmeyen kayıp veri analizi.');return
 st.subheader(analysis)
 if not isinstance(df,pd.DataFrame) or df.empty:
  st.session_state.pop(KEY,None);st.info('Önce veri yükleyin.');return
 if not df.columns.is_unique:
  st.session_state.pop(KEY,None);st.error('Benzersiz sütun adları gerekli.');return
 selected=st.multiselect('Bu analizde kullanılacak değişkenler',list(df.columns),
                         default=[c for c in cols if c in df],key='mc_columns')
 declared={}
 with st.expander('Değişken türleri ve varsayımlar',expanded=True):
  for c in selected:
   declared[c]=TYPES[st.selectbox(str(c)+' — değişken türü',list(TYPES),key='mc_type_'+str(c))]
  st.caption('Türler veriden kesin olarak çıkarılmaz. Kimlik/grup sütunlarını analiz değişkeni olarak seçmeyin.')
 confirm=st.checkbox('Seçili değişken türlerini ve yöntemin koşullarını açıkça onaylıyorum.',key='mc_types_confirm')
 targets=[];predictors=[];normal=False
 if analysis=='Regresyon ataması':
  targets=st.multiselect('Sürekli hedef değişkenler',selected,default=selected[:1],key='mc_targets')
  choices=[c for c in selected if c not in targets]
  predictors=st.multiselect('Yordayıcı değişkenler',choices,default=choices,key='mc_predictors')
  st.warning('Deterministik tek atama; artık varyansı veya çoklu atama belirsizliği eklenmez. Hedef sürekli, yordayıcı sürekli veya açık 0/1 olmalı; eksik yordayıcılar zincirleme doldurulmaz.')
  max_iter=MAX_ITER;tol=TOL
 else:
  normal=st.checkbox('Sürekli değişkenler için çok değişkenli normal model varsayımını kabul ediyorum.',key='mc_normal')
  st.warning('Normal model varsayımı veriden kanıtlanmaz. Anlamsız Little p değeri MCAR kanıtı değildir; MAR/MNAR ayrımı sağlamaz. EM doldurması tek koşullu ortalama atamasıdır; SH/GA/p üretilmez.')
  max_iter=MAX_ITER;tol=TOL
 settings=dict(engine_fingerprint=_engine_fingerprint(),analysis=analysis,columns=selected,variable_types=declared,confirmed=confirm,
               targets=targets,predictors=predictors,assume_normal=normal,max_iter=max_iter,tol=tol)
 key=_key(df,settings);saved=st.session_state.get(KEY)
 if saved and saved['key']!=key:st.session_state.pop(KEY,None);saved=None
 if st.button('Analizi çalıştır',key='mc_run',type='primary'):
  st.session_state.pop(KEY,None);saved=None
  try:
   if not selected or not confirm:raise ValueError('Değişkenleri ve tür/varsayım onayını tamamlayın.')
   if analysis=='Regresyon ataması':result=regression_impute(df,targets,predictors,variable_types=declared)
   else:
    if not normal:raise ValueError('Normal model için açık varsayım beyanı gerekli.')
    result=analyze_gaussian(df,selected,variable_types=declared,assume_normal=True,
                            test_mcar=analysis=='Little MCAR',max_iter=max_iter,tol=tol)
   payload=_payload(result,analysis,settings,key)
   saved=dict(key=key,engine=result,payload=payload,export_key=None);st.session_state[KEY]=saved
  except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:st.error(str(exc))
 if not saved:return
 payload=saved['payload'];displayed(payload['outcome']);meta=payload['metadata']
 st.caption(UNCERTIFIED_LABEL)
 for warning in meta['Uyarılar']:st.warning(warning)
 refused=meta['Durum'] in ('REFUSED','NOT_CONVERGED')
 if refused:st.error('Analiz geçerli sonuç üretmedi; doldurma/çıkarım sunulmadı.')
 for name,table in payload['tables'].items():
  with st.expander(name,expanded=False):st.dataframe(table,hide_index=True,use_container_width=True)
 if payload['data'] is not None:
  with st.expander('İşlenmiş veri — boş satırlar ve özgün kimlikler korunur',expanded=False):
   st.dataframe(payload['data'],use_container_width=True)
 export_key=fingerprint(payload)
 if saved['export_key']!=export_key:saved['files']=downloads(payload);saved['export_key']=export_key
 for ext,mime in [('csv','text/csv'),('xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'),('zip','application/zip'),('report','text/plain')]:
  st.download_button(analysis+' — '+('Yöntem ve sınırlılıklar' if ext=='report' else ext.upper()),saved['files'][ext],
                     'kayip_veri_'+{'Little MCAR':'little','Regresyon ataması':'regression','EM ataması':'em'}[analysis]+'.'+('txt' if ext=='report' else ext),
                     mime,key='mc_download_'+ext,on_click='ignore')
 if payload['data'] is not None and advice and {'source','page','columns'}<=set(advice):
  if st.button('İşlenmiş veriyi analize aktar',key='mc_accept'):
   from ui.missing_advisor_view import accept
   st.session_state['missing_advice']=advice
   accept(payload['data'],'regression' if analysis=='Regresyon ataması' else 'em',len(df),int(df[selected].isna().to_numpy().sum()))
