"""Fail-closed Streamlit route for the existing public multidimensional library."""
import io
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
from core.reproducible import displayed
from ui.presentation import essential
from ui.result_panels import titled
from core.irt_multidim import BIFACTOR_RECOVERY,MODELS,LIMITATION,fit,report,structure,support_matrix
from core.python_mirt_dif import fingerprint
from core import irt_multidim_factorized as factorized
from core import irt_multidim_rsm_stack as rsm
from core import irt_multidim_general_report as general
from reports.irt_multidim_report import downloads,figure,export_fingerprint
from core.irt_mirt_policy import profiles,evidence_fingerprint,COLD_INITIALIZATION
from core.irt_mirt_production import decorate_native,refresh_policy
from time import perf_counter
from core import mirt_advanced_report as advr
from core.mirt_r_backend import engine_available

KEY='mirt_multidim_result'

# Stable output keys belong to the original result and reproducibility bundle.
_TABLE_TITLES={
 'Summary':'Model özeti',
 'Fit':'Model Uyum İstatistikleri',
 'Output_scope':'Sonuçların yorumlanma koşulları',
 'Parameters':'Madde Parametreleri',
 'SharedSteps':'Ortak adım parametreleri',
 'Pattern':'Madde ve boyut yapısı',
 'Covariance':'Örtük boyutların kovaryans matrisi',
 'Correlation':'Örtük boyutların korelasyon matrisi',
 'Boundaries':'Parametre sınırları',
 'LoadingMatrix':'Madde ayırt edicilik vektörleri',
 'Joint_parameter_SD':'Ortak olabilirlik eğriliğine dayalı standart sapmalar',
 'Joint_parameter_covariance':'Ortak parametre kovaryans matrisi',
 'Conditional_item_Wald':'Madde parametreleri ve koşullu Wald güven aralıkları',
 'WLE':'Ağırlıklı olabilirlik puanları (WLE)',
 'WLEWeightedCovariance':'Ağırlıklı amaç fonksiyonunun ters eğriliği',
 'EAP':'Sonsal ortalama puanları (EAP)',
 'EAP_fixed_grid':'Sabit ızgarada EAP puanları',
 'MAP':'Sonsal mod puanları (MAP)',
 'PosteriorCovariance':'Kişi puanlarının sonsal kovaryansı',
 'SEM':'Koşullu ölçme hatası',
 'IIF':'Madde bilgi matrisleri',
 'TIF':'Test bilgi matrisleri',
 'Directional_TIF':'Yönlü test bilgisi',
 'Directional_IIF':'Yönlü madde bilgisi',
 'DerivedDiagnostics':'Türetilmiş sonuçların sınırlılıkları',
}


def _result_view(name, frame):
 """Localize known metadata only. Keep source frames and user labels intact."""
 if name=='Summary' and 'Setting' in frame:
  technical=['Engine','Python','Input_fingerprint','Joint_information_fingerprint','Advanced_route',
             'Production_status','Calibration_default_seconds','Continuation_seconds']
  if 'Value' in frame:
   # Keep unknown status content, especially item-specific refusals.
   internal=(frame['Setting'].eq('Status') & frame['Value'].isin(
    ['EXPERIMENTAL / NOT CERTIFIED','NUMERICALLY CERTIFIED / SCOPED']))
   frame=frame.loc[~internal]
  frame=frame.loc[~frame['Setting'].isin(technical)].copy()
  if 'Value' in frame:
   # Match metadata only. A failed probability comparison is a result limitation,
   # not a badge. Do not transfer evidence from the high-precision profile.
   withheld=frame['Setting'].eq('Inferential_status') & frame['Value'].eq('WITHHELD')
   frame.loc[withheld,'Setting']='İstatistiksel çıkarım'
   frame.loc[withheld,'Value']='Raporlanmadı'
   numerical=frame['Setting'].eq('Numerical_status')
   failed=numerical & frame['Value'].astype(str).str.startswith(
    'NOT VALIDATED: the default GRM bifactor profile FAILED the independent R probability gate;',na=False)
   frame.loc[failed,'Setting']='GRM bifaktör olasılıkları'
   frame.loc[failed,'Value']='Varsayılan profilde R uyumu sağlanmadı.'
   comparisons={
    'EXPERIMENTAL (single-fixture R agreement with the high-precision profile)':
     'Tek örnekte, yalnız yüksek hassasiyetli profilde R ile uyum gözlendi.',
    'EXPERIMENTAL (single-fixture R agreement)':'R ile uyum tek örnekte gözlendi.'}
   matched=numerical & frame['Value'].isin(comparisons)
   frame.loc[matched,'Value']=frame.loc[matched,'Value'].map(comparisons)
   frame.loc[matched,'Setting']='Sayısal karşılaştırma'
   frame.loc[frame['Setting'].eq('MAP') & frame['Value'].eq('NOT VALIDATED / DISABLED'),'Value']='MAP puanı raporlanmadı.'
   frame.loc[frame['Setting'].eq('Limitations') & frame['Value'].eq(advr.BIFACTOR_LIMITATION),'Value']=(
    'Madde SH ve GA değerleri ile uyum testlerinin p değerleri raporlanmadı. GRM için R uyumu yalnız yüksek hassasiyetli profilde gözlendi.')
 if name in ('DerivedDiagnostics','Output_scope'):
  frame=frame.copy()
  if 'Output' in frame:
   frame['Output']=frame['Output'].replace(_TABLE_TITLES)
  if 'Conditions' in frame:
   # The advanced model comparison is already reported in Summary.
   # Preserve the outcome-specific limitations for every unavailable statistic.
   if (name=='Output_scope' and frame['Conditions'].eq('Recorded fixtures only').any()
       and 'Inferential_status' in frame and frame['Inferential_status'].eq('WITHHELD').all()):
    frame=frame.drop(columns=['Numerical_status','Inferential_status'],errors='ignore')
   frame['Conditions']=frame['Conditions'].replace({
    'Recorded fixtures only':'Yalnızca incelenen örneklerde',
    'No validated method':'Bu koşullarda yöntem doğrulanmadı.'})
  if 'Qualification' in frame:
   frame['Qualification']=frame['Qualification'].replace({
    'Not supplied':'Raporlanmadı',
    'Numerical agreement is not inferential certification':'Sayısal uyum istatistiksel çıkarım için yeterli değildir.',
    'R comparison first16 fixture persons; conditional posterior, not frequentist coverage':
     'Sonsal belirsizlik madde kestirimlerine koşulludur. 16 kişilik sayısal karşılaştırma, güven aralığı kapsamını göstermez.',
    'Not supplied as p/SE/CI':'Bu sonuç için p değeri, SH veya GA raporlanmadı.'})
  if 'Status' in frame:
   frame['Status']=frame['Status'].replace({'WITHHELD':'Raporlanmadı','DESCRIPTIVE IDENTITY':'Betimsel'})
  frame=frame.rename(columns={'Output':'Çıktı','Scope':'Açıklama','Status':'Durum',
                             'Conditions':'Koşullar','Qualification':'Yorumlama sınırları'})
 return titled(frame,_TABLE_TITLES[name])


def _selected_weighted(saved,identifiers):
 from core import reproducible as capture
 from core.irt_mirt_weighted import fingerprint
 outcome=saved["outcome"];fit=outcome["fit"];coded=outcome["coded"]
 h=hashlib.sha256(repr(fingerprint()).encode())
 for k,v in sorted(fit.model.parameters.items()):h.update(k.encode());h.update(np.asarray(v).tobytes())
 h.update(pd.util.hash_pandas_object(pd.DataFrame(coded),index=True).to_numpy().tobytes())
 h.update(repr(identifiers).encode());key=h.hexdigest()
 entry=saved.get("weighted_person_cache")
 if entry is not None and entry["key"]==key and capture.restore_cached_producer(entry["result"],entry["producer"]):return entry["result"]
 out=capture.public_call("core.irt_mirt_weighted","person_scores",fit,coded,identifiers=identifiers)
 saved["weighted_person_cache"]=dict(key=key,result=out,producer=capture._ACTIVE.get())
 return out

def render(data=None,item_cols=(),id_col=None):
 st.subheader('🧬 Çok Boyutlu MTK (MIRT)')
 with st.expander('API ve bağımsız doğrulama kapsamı'):
  supported=support_matrix().copy()
  ready={v['model'] for v in profiles().values()}
  supported.loc[supported.Model.isin(ready),'Status']='SCOPED NUMERICAL PROFILES AVAILABLE / inference WITHHELD'
  # This hidden API matrix describes available models, not the fitted sample.
  supported.attrs['mirt_support_matrix']=True
  st.dataframe(supported,hide_index=True)
  st.caption('Kayıtlı 2D/3D 2PL/GRM karşılaştırmaları kayıtlı kapsamda sayısal uygulama doğrulamasıdır; çıkarımsal sertifikasyon değildir. Native profiller validation/mirt_stage1; ayrı SciPy profil/kısıt/engel matrisi validation/mirt_phase3 raporundadır.')
 upload=st.file_uploader('MIRT verisi (CSV/XLSX)',type=['csv','xlsx'],key='md_file')
 if upload:
  try:data=pd.read_excel(io.BytesIO(upload.getvalue())) if upload.name.endswith('.xlsx') else pd.read_csv(io.BytesIO(upload.getvalue()))
  except Exception as exc:st.session_state.pop(KEY,None);st.error(f'Veri okunamadı: {exc}');return
 if data is None or data.empty:st.session_state.pop(KEY,None);st.info('Veri yükleyin.');return
 if not data.columns.is_unique or any(not isinstance(c,str) for c in data):
  st.session_state.pop(KEY,None);st.error('Benzersiz metin sütun adları gerekli');return
 id_options=['(satır indeksi)']+list(data.columns)
 person=st.selectbox('Kişi kimliği',id_options,index=id_options.index(id_col) if id_col in data else 0,key='md_id')
 choices=[c for c in data if c!=person]
 items=st.multiselect('Maddeler',choices,default=[c for c in item_cols if c in choices] or choices,key='md_items')
 model=st.selectbox('MIRT modeli',MODELS+factorized.MODELS+rsm.MODELS+general.MODELS+tuple(advr.BIFACTOR_MODELS),index=MODELS.index('2PL'),key='md_model')
 current_profiles=profiles(model) if model in ('2PL','GRM','GPCM','PCM','Rasch','NRM') else {}
 # Preserve declarative input specs on evidence withdrawal; only the certificate is refreshed, never the fit.
 known=st.session_state.setdefault('md_profile_specs',{})
 known.update(current_profiles)
 available={name:spec for name,spec in known.items() if spec['model']==model}
 preset=st.selectbox('Kayıtlı CFA doğrulama profili (veri seçmez)', ['Özel yapı / deneysel']+list(available),key='md_profile') if available else 'Özel yapı / deneysel'
 cfg=available.get(preset)
 if cfg:st.info('Profil yalnız gözlenebilir yapı/ayarları uygular. Gizli dağılım varsayımları kullanıcı verisinden doğrulanamaz.')
 restricted=model in factorized.MODELS;stacked=model in rsm.MODELS;advanced=model in general.MODELS;c=.2;u=1.
 polybf=model in advr.BIFACTOR_MODELS;engine_choice=advr.ENGINES[0];high_precision=False
 st.warning(advr.BIFACTOR_LIMITATION if polybf else general.LIMITATION if advanced else LIMITATION)
 if stacked:st.warning(rsm.LIMITATION)
 if restricted or advanced:
  if restricted:st.warning(factorized.LIMITATION)
  c=st.number_input('Başlangıç alt asimptot c (kestirilir)' if advanced and general.CONFIG[model][1] else 'Sabit alt asimptot c (kestirilmez)',min_value=0.,max_value=.5,value=.2,step=.01,key='md_fixed_c')
  if model.startswith('4PL'):u=st.number_input('Başlangıç üst asimptot d (kestirilir)' if advanced and general.CONFIG[model][2] else 'Sabit üst asimptot d (kestirilmez)',min_value=.5,max_value=1.,value=.95,step=.01,key='md_fixed_u')
 if advanced and not general.CONFIG[model][1] and not general.CONFIG[model][2]:
  engine_choice=st.selectbox('Kestirim motoru (açık seçim; otomatik geçiş yok)',advr.ENGINES,key='md_engine')
  if engine_choice!=advr.ENGINES[0]:
   st.warning(advr.R_LIMITATION)
   ok_r,why_r=engine_available()
   (st.info if ok_r else st.error)(why_r)
 dims=st.selectbox('Boyut sayısı',[cfg['q']] if cfg else general.allowed_dimensions(model) if advanced else [4] if polybf else [2,3,4,5],key='md_dims')
 mode=st.selectbox('Yapı',['Doğrulayıcı'] if cfg or polybf else ['Doğrulayıcı','Keşfedici (pozitif, üçgen)'],key='md_mode')
 efa=mode.startswith('Keşfedici')
 corr_options=[{'full':'Tümü',True:'Yalnız F1–F2',False:'Ortogonal'}[cfg['correlated']]] if cfg else ['Tümü'] if advanced else ['Ortogonal'] if polybf else ['Ortogonal','Yalnız F1–F2','Tümü']
 corr=st.selectbox('Boyut korelasyonları',corr_options,key='md_corr')
 correlated={'Ortogonal':False,'Yalnız F1–F2':True,'Tümü':'full'}[corr]
 pattern=np.zeros((len(items),dims),int)
 if len(items):pattern[np.arange(len(items)),np.minimum(np.arange(len(items))*dims//len(items),dims-1)]=1
 if cfg and len(items)==cfg['k']:pattern=np.asarray(cfg['pattern'],int)
 if efa:
  pattern[:,:]=1;pattern[:min(dims,len(items)),:]=np.tril(np.ones((dims,dims),int))[:len(items),:]
 if model=='Bifactor' or polybf:
  groups=st.text_input('Özgül gruplar (madde sırasıyla 0,1,2…)',','.join(str(i*max(dims-1,1)//max(len(items),1)) for i in range(len(items))),key=f'md_groups_{dims}')
  chosen=groups
  st.caption(advr.BIFACTOR_LIMITATION if polybf else BIFACTOR_RECOVERY)
  if polybf:high_precision=st.checkbox('Yüksek hassasiyet profili (GRM bifactor için R uyumu yalnız bununla)',value=advr.BIFACTOR_MODELS[model]=='GRM',key='md_bf_hp')
 else:
  matrix=st.data_editor(pd.DataFrame(pattern,index=items,columns=[f'F{j+1}' for j in range(dims)]),key=f'md_profile_pattern_{preset}' if cfg else f'md_pattern_{len(items)}_{dims}_{efa}',num_rows='fixed',disabled=bool(cfg))
  chosen=matrix.to_numpy().tolist()
 if model=='GRM' and not cfg and correlated is False:
  high_precision=st.checkbox('Yüksek hassasiyet profili (açık seçim; tol 1e-11, ftol 1e-14)',value=False,key='md_grm_hp')
  if high_precision:st.caption(advr.HP_LIMITATION)
 if model=='GPCM' and efa and dims==2 and correlated is False and not cfg:
  high_precision=st.checkbox('MGPCM 2D keşfedici yüksek hassasiyet (açık seçim)',value=False,key='md_gpcm_hp')
  if high_precision:st.caption(advr.GPCM_HP_LIMITATION)
 labels=None
 if model=='NRM':
  observed=list(dict.fromkeys(str(v).strip().upper() for v in data[items].to_numpy().ravel() if pd.notna(v))) if items else []
  # Canonical numeric codes keep their explicit 0..3 reference order; this is not an achievement ordering.
  if set(observed)=={'0','1','2','3'}:observed=['0','1','2','3']
  labels=tuple(v.strip().upper() for v in st.text_input('Nominal etiketler: kod sırası, başarı sırası değil',','.join(observed),key='md_labels').split(','))
 nodes=st.selectbox('Eksen başına GH düğümü',[cfg['n_quadpts']] if cfg else [21,41,61] if restricted or stacked else [5,7] if polybf else {2:[9,15,21,31,41],3:[5,9,15],4:[5,7],5:[5]}[dims],index=({2:1,3:2}[dims] if advanced else 1 if polybf else 0),key=f'md_general_quad_{dims}' if advanced else f'md_quad_{dims}')
 iterations=st.number_input('Maksimum iterasyon',min_value=1,max_value=3000,value=cfg['max_iter'] if cfg else 2000 if advanced else 1000,step=100,key='md_profile_iter' if cfg else 'md_general_iter' if advanced else 'md_iter',disabled=bool(cfg))
 tolerance=st.number_input('Göreli amaç toleransı (SciPy)' if advanced else 'EM toleransı',min_value=1e-15 if advanced else 1e-10,max_value=1e-3,value=cfg['tol'] if cfg else 1e-13 if advanced else 1e-7,format='%.10g',key='md_profile_tol' if cfg else 'md_general_tol' if advanced else 'md_tol',disabled=bool(cfg))
 settings=dict(engine=engine_choice,high_precision=high_precision,c=c,u=u,items=items,person=person,model=model,dims=dims,efa=efa,correlated=correlated,pattern=chosen,labels=labels,n_quadpts=nodes,max_iter=int(iterations),tol=tolerance)
 key=fingerprint(data,settings);saved=st.session_state.get(KEY)
 if saved and saved['key']!=key:st.session_state.pop(KEY,None);saved=None
 try:
  if not items:raise ValueError('Maddeleri seçin')
  if cfg and len(items)!=cfg['k']:raise ValueError(f"Kayıtlı profil {cfg['k']} madde gerektirir; özel yapı deneysel olarak kullanılabilir.")
  ids=data.index.tolist() if person==id_options[0] else data[person].tolist()
  if pd.Series(ids).isna().any() or not pd.Index(ids).is_unique:raise ValueError('Kimlikler eksiksiz ve benzersiz olmalı')
  if polybf:
   chosen=[int(v.strip()) for v in chosen.split(',')]
   if len(chosen)!=len(items) or len(set(chosen))+1!=dims:raise ValueError('Bifactor: boyut=özgül grup+1; grup başına ≥3 madde')
   advr.adv.bifactor_pattern(np.asarray(chosen))
  elif model=='Bifactor':
   chosen=[int(v.strip()) for v in chosen.split(',')]
   if len(chosen)!=len(items) or len(set(chosen))+1!=dims or efa or correlated:raise ValueError('Bifactor: ortogonal, boyut=özgül grup+1; grup başına ≥3 madde')
  elif restricted:factorized.validate(data[items],chosen,correlated,efa,c,u)
  elif stacked:rsm.validate(data[items],chosen,correlated,efa)
  elif advanced:general.specification(data[items],model,chosen,correlated,efa,c,u)
  else:structure(chosen,correlated,efa)
 except Exception as exc:st.session_state.pop(KEY,None);st.error(f'Ön kontrol: {exc}');return
 cost=f'{len(data)*dims} yapısal satır × {nodes} GH düğümü; TEK ortak adım kestirimi' if stacked else f'{dims} bağımsız blok × {nodes} GH düğümü' if restricted else f'{nodes**dims} GH düğümü'
 st.caption(f'{len(data)} kişi × {len(items)} madde; {cost}. Eksik veri otomatik doldurulmaz. İşlem bütçesi aşılırsa kestirim engellenir.')
 if st.button('MIRT kestir',key='md_run',type='primary'):
  st.session_state.pop(KEY,None);saved=None
  try:
   started=perf_counter();outcome=None
   with st.spinner('Deneysel SciPy genel CFA marjinal ML kestirimi' if advanced else 'Gerçek Python mirt marjinal ML kestirimi'):
    if polybf:result=advr.bifactor_report(data[items],chosen,model,high_precision=high_precision,n_quadpts=nodes,max_iter=int(iterations),tol=tolerance,person_ids=ids)
    elif advanced and engine_choice!=advr.ENGINES[0]:result=advr.native_r_report(data[items],model,chosen,c=c,u=u,n_quadpts=nodes,max_iter=int(iterations),tol=max(tolerance,1e-12),person_ids=ids)
    elif model=='GRM' and high_precision:result=advr.grm_high_precision_report(data[items],chosen,exploratory=efa,n_quadpts=nodes,person_ids=ids)
    elif model=='GPCM' and high_precision:result=advr.gpcm_high_precision_report(data[items],chosen,n_quadpts=nodes,max_iter=int(iterations),tol=tolerance,person_ids=ids)
    elif restricted:result=factorized.report(factorized.fit(data[items],model,chosen,correlated=correlated,exploratory=efa,c=c,u=u,n_quadpts=nodes,max_iter=int(iterations),tol=tolerance),ids)
    elif advanced:result=general.fit_report(data[items],model,chosen,correlated=correlated,exploratory=efa,c=c,u=u,n_quadpts=nodes,max_iter=int(iterations),tol=tolerance,person_ids=ids)
    elif stacked:result=rsm.report(rsm.fit(data[items],model,chosen,correlated=correlated,exploratory=efa,n_quadpts=nodes,max_iter=int(iterations),tol=tolerance),ids)
    else:
     outcome=fit(data[items],model,chosen,correlated=correlated,n_quadpts=nodes,max_iter=int(iterations),tol=tolerance,labels=labels,exploratory=efa)
     # Only this actual native call omitted start_values; never infer cold provenance from a model label.
     if model=='NRM':outcome=dict(outcome,initialization=COLD_INITIALIZATION)
     fitted_at=perf_counter();base_result=report(outcome,ids)
     result=decorate_native(outcome,base_result,ids,extra_metadata=dict(Input_fingerprint=key,ID_column=person,
                              Calibration_seconds=fitted_at-started,Base_reporting_seconds=perf_counter()-fitted_at))
     from core.reproducible import public_call
     with st.spinner('Kişi puanları hesaplanıyor'):result=public_call('core.irt_multidim_modes','refine',outcome,result)
   if outcome is None or model not in ('2PL','GRM','GPCM','PCM','Rasch','1PL (a=1)','NRM') or efa:
    result['metadata']['Input_fingerprint']=key;result['metadata']['ID_column']=person
   saved=dict(key=key,result=result,outcome=outcome,policy_proof=evidence_fingerprint());st.session_state[KEY]=saved
  except Exception as exc:st.error(f'Kestirim/raporlama başarısız: {exc}')
 if not saved:return
 if saved.get('outcome') is not None and saved.get('policy_proof')!=evidence_fingerprint():
  from core.reproducible import public_call
  saved['result']=public_call('core.irt_multidim_modes','refine',saved['outcome'],refresh_policy(saved['outcome'],saved['result']));saved['policy_proof']=evidence_fingerprint()
  saved.pop('bundle_key',None)
 result=saved['result']
 person_method=st.radio('Kişi puanlama yöntemi',['EAP / MAP','WLE'],horizontal=True,key='md_person_method')
 weighted_error=None
 if person_method=='WLE':
  try:
   if saved.get('outcome') is None:raise ValueError('Bu model için doğrulanmış WLE yolu yok.')
   weighted=_selected_weighted(saved,ids)
   result=dict(metadata=dict(result['metadata'],**weighted['metadata']),tables=dict(result['tables'],**weighted['tables']))
   result['metadata']['Limitations']=str(result['metadata'].get('Limitations',''))+' '+weighted['metadata']['WLE_uncertainty']
  except (ValueError,TypeError)as exc:weighted_error=str(exc)
 if saved.get('outcome') is not None and 'Joint_parameter_SD' in result['tables']:
  declared=st.checkbox('Show asymptotic item intervals under the stated regular-model and missingness assumptions',value=False,key='md_conditional_wald')
  from core.mirt_conditional_wald import NOTE
  from core.reproducible import public_call
  st.caption(NOTE)
  if declared:result=public_call('core.mirt_conditional_wald','add',saved['outcome'],result,assumptions_declared=True)
 tables=result['tables'];displayed(result)
 if result['metadata'].get('Missing_cells',0):st.caption('Eksik yanıtlar atanmadan kullanıldı. Tamamen yanıtsız kişilere puan verilmez; kişi tablosunda yanıt sayısı gösterilir.')
 st.info(str(result['metadata'].get('Status','EXPERIMENTAL / NOT CERTIFIED')))
 st.caption(str(result['metadata'].get('Limitations','')))
 if not result['metadata']['Converged']:st.error('Kestirim yakınsamadı. Madde parametreleri geçicidir. Kişi puanları ve eğriler raporlanmadı.')
 if result['metadata'].get('At_box_bound'):st.warning(essential('Kutu sınırında parametre var. Parametre sınırları tablosunda belirtilen yükleri, eşikleri ve standart hataları yorumlamayın. Örneklemi ve model yapısını gözden geçirin.'))
 tabs=st.tabs(['Özet / yakınsama','Parametreler / yapı','Kişi puanları','Bilgi / SEM','Eğriler','Raporlar'])
 for tab,names in zip(tabs[:4],[['Summary','Fit','Output_scope'],['Parameters','SharedSteps','Pattern','Covariance','Correlation','Boundaries','LoadingMatrix','Joint_parameter_SD','Joint_parameter_covariance','Conditional_item_Wald'],(['WLE','WLEWeightedCovariance'] if person_method=='WLE' else ['EAP','EAP_fixed_grid','MAP','PosteriorCovariance']),['SEM','IIF','TIF','Directional_TIF','Directional_IIF','DerivedDiagnostics']]):
  with tab:
   for name in names:
    if name in tables:
     st.dataframe(_result_view(name,tables[name]),hide_index=True)
 with tabs[1]:
  if 'LoadingMatrix' in tables:
   import plotly.graph_objects as go
   t=tables['LoadingMatrix'];names=t.Item.astype(str)
   if 'Category' in t:names=names+' / '+t.Category.astype(str)
   m=t.filter(regex='^a[1-5]$')
   st.plotly_chart(go.Figure(go.Heatmap(z=m.to_numpy(),x=m.columns,y=names)).update_layout(title='IRT ayırıcılık vektörleri — standartlaştırılmış FA yükleri değildir'),key='md_loading_heatmap',use_container_width=True)
 with tabs[2]:
  if weighted_error:st.warning(weighted_error)
  if person_method=='EAP / MAP' and result['metadata'].get('Person_integration'):
   meta=result['metadata'];st.caption(essential(meta['Person_integration']))
   if 'LogLik_accurate_at_estimates' in meta:
    st.dataframe(pd.DataFrame([{'Sabit ızgaranın en büyük hatası (EAP veya SS)':meta['Fixed_grid_largest_error'],'Hatası 0,01 üzerinde olan kişi':meta['Persons_fixed_grid_error_above_0_01'],'Log-olabilirlik (sabit ızgara)':meta['LogLik'],'Log-olabilirlik (doğru integral, aynı maddeler)':meta['LogLik_accurate_at_estimates']}]),hide_index=True)
    st.caption(essential('Madde kestirimleri sabit ızgarayla bulunmuştur. İki log-olabilirlik farklıysa düğüm sayısını artırıp modeli yeniden kestirin.'))
  if person_method=='EAP / MAP' and 'EAP' in tables and {'F1','F2'}<=set(tables['EAP']):
   import plotly.graph_objects as go
   t=tables['EAP']
   st.plotly_chart(go.Figure(go.Scattergl(x=t.F1,y=t.F2,mode='markers',text=t.ID.astype(str))).update_layout(title='Koşullu EAP kişi puanları — F1/F2 görünümü',xaxis_title='F1',yaxis_title='F2'),key='md_person_scatter',use_container_width=True)
 with tabs[3]:
  if 'Directional_TIF' in tables:
   import plotly.graph_objects as go
   d=tables['Directional_TIF'];cut=tables['SEM'].query('Theta2 == 0')[['Node','Theta1']]
   g=go.Figure()
   for name,part in d.merge(cut,on='Node').groupby('Direction'):
    part=part.sort_values('Theta1');g.add_scatter(x=part.Theta1,y=part.Information,name=str(name))
   st.plotly_chart(g.update_layout(title="Yönlü test bilgisi e′I(θ)e; diğer koordinatlar 0",xaxis_title='F1',yaxis_title='Bilgi'),key='md_directional_plot',use_container_width=True)
 item=items[0];category=result['metadata']['Labels'][0]
 with tabs[4]:
  if 'Curves' in tables:
   item=st.selectbox('Eğri maddesi',items,key='md_plot_item');category=st.selectbox('Kategori',list(result['metadata']['Labels']),key='md_plot_cat')
   if 'Directional_Curves' in tables:
    import plotly.graph_objects as go
    trace=tables['Directional_Curves']
    direction=st.selectbox('Tepki eğrisi yönü',trace.Direction.unique().tolist(),key='md_plot_direction')
    p=trace[(trace.Item==item)&(trace.Direction==direction)]
    g=go.Figure()
    for name,part in p.groupby('Category'):g.add_scatter(x=part.Theta,y=part.Probability,name=str(name))
    st.plotly_chart(g.update_layout(title=f'{item}: θ=t e doğrultusunda kategori olasılıkları',xaxis_title='t',yaxis_title='Olasılık'),key='md_directional_response',use_container_width=True)
   # The export bundle already renders this exact figure (same figure() call); reuse its PNG instead of
   # rebuilding the matplotlib figure on every rerun. Rebuilt only when result/item/category change.
   bundle_key=export_fingerprint(result,item,category)
   if saved.get('bundle_key')!=bundle_key:saved['bundle']=downloads(result,item,category);saved['bundle_key']=bundle_key
   if saved['bundle']['png'] is not None:st.image(saved['bundle']['png'],use_container_width=True)
   else:
    fig=figure(result,item,category);st.pyplot(fig)
    import matplotlib.pyplot as plt
    plt.close(fig)
 with tabs[5]:
  bundle_key=export_fingerprint(result,item,category)
  if saved.get('bundle_key')!=bundle_key:saved['bundle']=downloads(result,item,category);saved['bundle_key']=bundle_key
  for ext,mime in [('csv','text/csv'),('xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'),('png','image/png'),('zip','application/zip'),('report','text/markdown')]:
   if saved['bundle'][ext] is not None:st.download_button('MIRT — '+ext.upper(),saved['bundle'][ext],'mirt_results.'+('md' if ext=='report' else ext),mime,key='md_download_'+ext)
