"""Actual small engine/UI/export contracts. No Monte Carlo or independent R run."""
import io
import zipfile
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
import ui.missing_completion_view as view

SCRIPT="""import streamlit as st
from ui.missing_completion_view import render
render(st.session_state['frame'],['y','x'],st.session_state['analysis'])
"""

def page(frame,analysis):
 at=AppTest.from_string(SCRIPT,default_timeout=60)
 at.session_state['frame']=frame;at.session_state['analysis']=analysis
 at.run();assert not at.exception
 return at

def frame():
 x=np.array([-2,-1.5,-1,-.5,0,.5,1,1.5,2,2.5,3,3.5],float)
 y=np.array([-.4,-1,.2,-.8,.3,.1,.9,.4,1.8,1.1,2.7,2.2],float)
 return pd.DataFrame({'ID':['P'+str(i) for i in range(len(x))],'y':y,'x':x},index=['r'+str(i) for i in range(len(x))])

def test_regression_real_result_exports_unchanged_cache_and_stale_suppression(monkeypatch):
 df=frame();df.loc['r3','y']=np.nan
 calls=[];actual=view.regression_impute
 def counted(*args,**kwargs):calls.append(1);return actual(*args,**kwargs)
 monkeypatch.setattr(view,'regression_impute',counted)
 at=page(df,'Regresyon ataması')
 at.checkbox(key='mc_types_confirm').check().run()
 at.button(key='mc_run').click().run();assert not at.exception
 saved=at.session_state[view.KEY];assert len(calls)==1
 result=saved['payload']['data'];assert np.isfinite(result.loc['r3','y'])
 pd.testing.assert_series_equal(result.ID,df.ID)
 np.testing.assert_array_equal(result.loc[df.y.notna(),'y'],df.loc[df.y.notna(),'y'])
 files=saved['files'];csv=pd.read_csv(io.BytesIO(files['csv']),index_col=0)
 excel=pd.read_excel(io.BytesIO(files['xlsx']),sheet_name='İşlenmişVeri',index_col=0)
 np.testing.assert_allclose(csv.y,result.y,rtol=1e-12)
 np.testing.assert_allclose(excel.y,result.y,rtol=1e-12)
 with zipfile.ZipFile(io.BytesIO(files['zip'])) as archive:
  assert archive.read('sonuc.csv')==files['csv'] and archive.read('sonuclar.xlsx')==files['xlsx']
  assert 'WITHHELD' in archive.read('metadata.json').decode()
 assert 'p' not in saved['payload']['tables']['Özet']
 at.run();assert not at.exception and len(calls)==1
 assert at.session_state[view.KEY]['files']['xlsx'] is files['xlsx']
 at.selectbox(key='mc_type_y').select('Nominal').run()
 assert not at.exception and view.KEY not in at.session_state and not at.get('download_button')
 # Revisit the identical valid input/cache: no new calculation is necessary.
 at.selectbox(key='mc_type_y').select('Sürekli').run()
 at.session_state[view.KEY]=saved;at.run();assert at.get('download_button') and len(calls)==1
 changed=df.copy();changed.loc['r0','x']+=.1;at.session_state['frame']=changed;at.run()
 assert not at.exception and view.KEY not in at.session_state and not at.get('download_button')
 assert len(calls)==1

def test_actual_little_conditional_p_and_em_nonconvergence_withhold_data(monkeypatch):
 df=frame();df.loc[['r2','r8'],'x']=np.nan;df.loc[['r4','r9'],'y']=np.nan
 df.loc['blank']=['BLANK',np.nan,np.nan]
 at=page(df,'Little MCAR')
 at.checkbox(key='mc_types_confirm').check().run();at.checkbox(key='mc_normal').check().run()
 at.button(key='mc_run').click().run();assert not at.exception
 saved=at.session_state[view.KEY];engine=saved['engine']
 assert engine['status']=='ASYMPTOTIC',engine['reason']
 assert engine['fit']['converged'] and engine['fit']['all_missing_rows']==1
 assert saved['payload']['data'] is None  # Little is a diagnostic, never an imputation action.
 assert 0<=engine['p']<=1 and 'ASYMPTOTIC' in engine['p_status']
 assert saved['payload']['tables']['Özet'].p.iloc[0]==engine['p']
 at.checkbox(key='mc_normal').uncheck().run()
 assert view.KEY not in at.session_state and not at.get('download_button')
 at.session_state['analysis']='EM ataması';at.run()
 at.checkbox(key='mc_normal').check().run()
 monkeypatch.setattr(view,'MAX_ITER',1)
 at.run()
 at.button(key='mc_run').click().run();assert not at.exception
 saved=at.session_state[view.KEY]
 assert not saved['engine']['converged'] and saved['payload']['data'] is None
 assert 'p' not in saved['payload']['tables']['Özet']
 assert 'İşlenmişVeri' not in pd.ExcelFile(io.BytesIO(saved['files']['xlsx'])).sheet_names


def test_real_page_word_capture_keeps_valid_report_without_refitting():
 from pathlib import Path
 from docx import Document
 df=frame();df.loc["r3","y"]=np.nan
 at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"pages/90_Kayip_Veri_Analizi_ve_Atama.py"),default_timeout=180)
 at.session_state["raw_df"]=df;at.session_state["item_cols"]=["y","x"]
 at.run();assert not at.exception
 at.selectbox(key="missing_analysis").select("Regresyon ataması").run()
 at.checkbox(key="mc_types_confirm").check().run()
 at.button(key="mc_run").click().run();assert not at.exception
 history=at.session_state["_academic_history"]["Eksik Veri ve Atama"]
 docx=history["docx"];parsed=Document(io.BytesIO(docx));assert parsed.tables
 text=" ".join(p.text for p in parsed.paragraphs)+" "+" ".join(c.text for t in parsed.tables for row in t.rows for c in row.cells)
 assert "tek atama" in text.lower()
 at.run();assert not at.exception
 assert at.session_state["_academic_history"]["Eksik Veri ve Atama"]["docx"] is docx
 changed=df.copy();changed.loc["r0","x"]+=.25
 at.session_state["raw_df"]=changed;at.run()
 assert not at.exception and view.KEY not in at.session_state
