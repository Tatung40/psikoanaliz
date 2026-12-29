"""Covariance-only multivariate REML panel executed by its recorded validation; the page is ui/gtheory_view.py."""
import json

import numpy as np
import pandas as pd
import streamlit as st

from core import multivariate_reml as mv_reml
from core.python_mirt_dif import fingerprint
from core.reproducible import displayed
from ui.dimensionality_localfit_view import _safe, _xlsx, _zip


def _downloads(tables, settings, prefix):
    files = {k+'.csv':_safe(v).to_csv(index=True).encode('utf-8-sig') for k,v in tables.items()}
    files['tables.xlsx'] = _xlsx(tables)
    files['settings.json'] = json.dumps(settings,ensure_ascii=False,indent=2,default=str).encode()
    from ui.i18n import current, export_bytes
    if current() == "en":
        files = {k: export_bytes(v, k, locale="en") for k, v in files.items()}
    st.download_button('XLSX indir',files['tables.xlsx'],prefix+'.xlsx',key=prefix+'_xlsx',on_click='ignore')
    st.download_button('ZIP (CSV/XLSX/ayarlar)',_zip(files),prefix+'.zip',key=prefix+'_zip',on_click='ignore')


def _multivariate(data):
    st.subheader('Çok değişkenli G — deneysel MV-REML')
    st.warning('Deneysel çapraz birey × yüzey REML. En fazla 256 gözlenen puan, 2–5 boyut. Yalnız kovaryans; G/Phi ve GA yok.')
    selected={}
    cols=list(data.columns)
    for label,key,defaults in [('Birey','person',('p','Person')),('Yüzey','facet',('i','Item')),
                               ('Boyut','dimension',('Dimension','dimension')),('Puan','score',('score','Score'))]:
        default=next((c for c in defaults if c in cols),cols[0])
        selected[key]=st.selectbox('Çok değişkenli '+label,cols,index=cols.index(default),key='gt_mv_'+key)
    key=fingerprint(data,(selected,'MV-REML-canonical-v1'))
    if st.session_state.get('gt_mv_key')!=key:
        st.session_state.pop('gt_mv_result',None);st.session_state['gt_mv_key']=key
    if st.button('Çok değişkenli G çalışmasını çalıştır',key='gt_mv_run'):
        st.session_state.pop('gt_mv_result',None)
        try:st.session_state['gt_mv_result']={'raw':mv_reml.multivariate(data,**selected)}
        except (ValueError,TypeError,KeyError,np.linalg.LinAlgError)as exc:st.error(str(exc))
    result=st.session_state.get('gt_mv_result')
    if result:
        raw=result['raw'];displayed(raw)
        st.caption('EXPERIMENTAL — Deneysel çok değişkenli REML (yalnız kovaryans)')
        tables={name+'_raw':pd.DataFrame(M,index=raw['dimensions'],columns=raw['dimensions'])for name,M in raw['matrices'].items()}
        for name,table in tables.items():
            st.subheader(name);st.dataframe(table)
        st.json(raw['diagnostics'])
        _downloads(tables,{**raw['settings'],'status':raw['status'],'dimensions':raw['dimensions'],'diagnostics':raw['diagnostics']},'gt_mv')
