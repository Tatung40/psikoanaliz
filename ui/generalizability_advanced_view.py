"""Advanced G-theory panels; cached outputs/exports invalidate on actual inputs."""
import io
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core import generalizability_advanced as ga
from core import multivariate_reml as mv_reml
from core.python_mirt_dif import fingerprint
from core.reproducible import displayed
from ui.dimensionality_localfit_view import _safe, _xlsx, _zip, _png_lines


def _downloads(tables, settings, prefix):
    files = {k+'.csv':_safe(v).to_csv(index=True).encode('utf-8-sig') for k,v in tables.items()}
    files['tables.xlsx'] = _xlsx(tables)
    files['settings.json'] = json.dumps(settings,ensure_ascii=False,indent=2,default=str).encode()
    from ui.i18n import current, export_bytes
    if current() == "en":
        files = {k: export_bytes(v, k, locale="en") for k, v in files.items()}
    st.download_button('XLSX indir',files['tables.xlsx'],prefix+'.xlsx',key=prefix+'_xlsx',on_click='ignore')
    st.download_button('ZIP (CSV/XLSX/ayarlar)',_zip(files),prefix+'.zip',key=prefix+'_zip',on_click='ignore')


def render(data, result=None, multivariate_only=False):
    if multivariate_only:
        _multivariate(data)
        return
    _structured_design(data)
    st.subheader('Veri setimi nasıl hazırlamalıyım?')
    st.info('Her satır bir puanlama olayıdır. Birey = ölçme nesnesi; madde/görev/puanlayıcı = yüzey; '
            'Dimension = alt ölçek; Score = gözlenen sayısal puan. Çok değişkenli yolda aynı birey×yüzey olayları '
            'her boyutta bulunmalıdır. Yuvalı alt yüzey kimlikleri ebeveynler arasında benzersiz olmalıdır.')
    with st.expander('Deterministik örnekler ve bilimsel kapsam',expanded=False):
        design = st.selectbox('Örnek desen',list(ga.gt.DESIGNS),key='gt_example_design')
        ex = ga.example('balanced')
        if design=='p x i':ex=ex[ex.r==0].drop(columns='r')
        if design=='p x r':ex=ex[ex.i==0].drop(columns='i')
        if design=='p x (r:i)':ex=ex.assign(r=ex.i*3+ex.r)
        if design=='p x (i:r)':ex=ex.assign(i=ex.r*4+ex.i)
        ex=ex.iloc[1:].reset_index(drop=True)
        ex=ex.rename(columns={'p':'Person','i':'Item','r':'Rater','score':'Score'})
        st.download_button('Eksik hücreli REML örneği CSV',ex.to_csv(index=False).encode(),
                           'G_REML_'+design.replace(' ','')+'.csv',key='gt_example_reml_csv',on_click='ignore')
        st.download_button('Eksik hücreli REML örneği XLSX',_xlsx({'Veri':ex}),
                           'G_REML_ornek.xlsx',key='gt_example_reml_xlsx',on_click='ignore')
        mv = ga.example('multivariate').rename(columns={'p':'Person','i':'Item','score':'Score'})
        st.download_button('Çok değişkenli örnek CSV',mv.to_csv(index=False).encode(),
                           'G_multivariate.csv',key='gt_example_mv_csv',on_click='ignore')
        st.download_button('Çok değişkenli örnek XLSX',_xlsx({'Veri':mv}),
                           'G_multivariate.xlsx',key='gt_example_mv_xlsx',on_click='ignore')
        st.caption('Yerel R yoksa REML NOT EXECUTED. facet doğrudan kurulmaz: zorunlu dışlanan bağımlılıkları vardır. '
                   'Sabit yüzeyler, genel çok değişkenli REML ve keyfi evren/hata tanımları UNSUPPORTED. '
                   'PRMSE/VAR: bağımsız yöntem tanımı doğrulanmadı; hesap ve sertifikasyon kapalı.')
        st.caption('Yeni REML G/D sayısal kanıtı: p×i, p×r, p×i×r ve p×(r:i) kayıtlı örnekleri. '
                   'p×(i:r) sıfır-sınırında yalnız tanımlanmış kovaryans yapısı ve varyans-KKT kapıları geçerse nokta G/Phi/SEM/D açıktır. '
                   'Diğer veriler için genel geçerlilik iddiası yoktur.')
    if result is not None:
        if 'diagnostics' in result:
            st.subheader('REML tanıları')
            st.dataframe(result['diagnostics'])
            st.warning('Tanımlanamayan veya durağanlık kapısını geçmeyen çözümde katsayı bastırılır; sıfır sınırı tek başına ret değildir. BLUP birey puanı IRT theta değildir; '
                       'koşullu SD, varyans bileşeninin SE/GA ölçüsü değildir.')
            st.dataframe(result['random_effects'])
            people=result['random_effects'].query("term == 'p'")
            st.plotly_chart(px.scatter(people,x='deviation',y='original_label',error_x='conditional_sd',
                title='Birey rastgele etkileri ±1 koşullu SD (parametre GA değil)'),use_container_width=True)
            if len(result['profile_ci']):
                st.caption('Varyans bileşenlerinin R profil-olabilirlik GA uçları; SD uçları karesine dönüştürülmüştür.')
                st.dataframe(result['profile_ci'])
        if result['status'] in ('LIBRARY TESTED','NUMERICALLY VALIDATED','BOUNDARY POINT / LIMITED NUMERICAL'):
            st.subheader('D tasarım optimizasyonu / duyarlılık')
            upper={f:int(st.number_input(f'Arama üst sınırı {f}',1,100,max(10,n),key='gt_search_'+f))
                   for f,n in result['counts'].items() if f!='p'}
            target=float(st.number_input('Arama hedefi (G ve Phi)',.01,1.,.8,.01,key='gt_search_target'))
            cost=float(st.number_input('Olay başına maliyet',0.,100000.,1.,key='gt_search_cost'))
            maxcost=float(st.number_input('Birey başına bütçe (0 = sınır yok)',0.,1000000.,0.,key='gt_search_budget'))
            searchkey=fingerprint(data,(st.session_state.get('gt_key'),upper,target,cost,maxcost))
            if st.session_state.get('gt_search_key')!=searchkey:
                st.session_state.pop('gt_search_result',None);st.session_state['gt_search_key']=searchkey
            if st.button('Sınırlı D aramasını çalıştır',key='gt_search_run'):
                st.session_state.pop('gt_search_result',None)
                try:
                    ranges={'p':[result['counts']['p']],**{f:list(range(1,n+1)) for f,n in upper.items()}}
                    st.session_state['gt_search_result']=ga.optimize_design(result,ranges,target,target,cost,budget=maxcost or None)
                except ValueError as exc:st.error(str(exc))
            search=st.session_state.get('gt_search_result')
            if search:
                st.caption('Yalnız girilen sınırlar içindeki en ucuz dengeli hedef. Yeni kalibrasyon yapılmaz; evrensel tasarım sertifikası değildir.')
                st.dataframe(search['recommendation'])
                if search['recommendation'].empty:st.info('Bu sınırlar/bütçe/hedefler içinde uygun tasarım yok.')
                st.dataframe(search['candidates'])
                st.plotly_chart(px.scatter(search['candidates'],x='cost_per_person',y='phi^2',color='pareto',
                                           title='Maliyet / güvenirlik ve Pareto sınırı'),use_container_width=True)
                _downloads({k:search[k] for k in ('candidates','recommendation')},search['settings'],'gt_optimization')
            if st.checkbox('Kare kayıp modelinde Phi-cut göster',value=False,key='gt_cut_show'):
                cut=float(st.number_input('Kesim puanı',value=0.,key='gt_cut'))
                mean=result['settings'].get('model_mean',result['settings'].get('library_input',{}).get('center'))
                row=result['errors'].iloc[0]
                plugin = ga.phi_cut(row.universe,row.absolute_error,mean,cut)
                st.metric('Phi-cut (kare kayıp)',f"{plugin:.6f}")
                summary = {"Kesim puanı": cut, "Phi-cut (kare kayıp)": plugin}
                spread = result["settings"].get("model_mean_variance")
                if spread is not None:
                    try:
                        adjusted = ga.phi_cut(row.universe, row.absolute_error, mean, cut, spread)
                        summary.update({"Ortalama varyansı": spread, "Düzeltilmiş Phi-cut": adjusted})
                        st.metric("Phi-cut (ortalama varyansı düzeltmesi)", f"{adjusted:.6f}")
                    except ValueError as exc:
                        st.caption(str(exc))
                    st.caption("İlk değer doğrudan kestirimdir. Düzeltme yalnız kareli uzaklığa uygulanır. Oranın yansızlığı garanti edilmez.")
                st.download_button("Phi-cut sonuçları — CSV", _safe(pd.DataFrame([summary])).to_csv(index=False).encode("utf-8-sig"),
                                   "phi_cut.csv", "text/csv", key="gt_cut_csv", on_click="ignore")
                st.caption('Standart Phi veya sınıflama doğruluğu değildir; beklenen kareli kesim uzaklığı oranıdır. Parametre GA üretmez.')
    return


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


def _structured_design(data,enabled=False):
    from ui.i18n import t, language
    def text(key):return t('gtdesign.'+key,language(st.session_state))
    with st.expander(text('title'),expanded=False):
        if not enabled and not st.checkbox(text('enable'),key='gt_structured_enable'):return
        st.caption(text('scope'));st.warning(text('warning'))
        preset=st.selectbox(text('preset'),['custom','p:i:r','p:r:i','(p:i) x r','(p:r) x i'],key='gt_structured_preset',
            format_func=lambda x:text('custom')if x=='custom'else x)
        facets=st.multiselect(text('facets'),['p','i','r','s','t'],default=['p','i','r'],key='gt_structured_facets')
        parents={}
        for f in facets:
            parents[f]=st.multiselect(text('parents')+' '+f,[q for q in facets if q!=f],key='gt_structured_parent_'+f)
        fixed=st.multiselect(text('fixed'),[f for f in facets if f!='p'],key='gt_structured_fixed')
        replicated=st.checkbox(text('rep'),key='gt_structured_rep')
        spec=dict(facets=facets,parents={f:p for f,p in parents.items()if p},fixed=fixed,replicated=replicated)
        if preset!='custom':
            # Keep schema construction in the shared mapped analyzer.
            ps={'p:i:r':{'p':['i'],'i':['r']},'p:r:i':{'p':['r'],'r':['i']},
                '(p:i) x r':{'p':['i']},'(p:r) x i':{'p':['r']}}
            spec=dict(facets=['p','i','r'],parents=ps[preset],fixed=[],replicated=True)
        columns={}
        for f in spec['facets']:
            options=list(data.columns);default=options.index(f)if f in options else min(len(columns),len(options)-1)
            columns[f]=st.selectbox(f,options,index=default,key='gt_structured_column_'+f)
        options=list(data.columns)
        score=st.selectbox(text('score'),options,index=options.index('score')if 'score'in options else len(options)-1,key='gt_structured_score')
        key=fingerprint(data,(spec,columns,score))
        if st.session_state.get('gt_structured_key')!=key:
            st.session_state.pop('gt_structured_result',None);st.session_state['gt_structured_key']=key
        if st.button(text('run'),key='gt_structured_run'):
            st.session_state.pop('gt_structured_result',None)
            try:st.session_state['gt_structured_result']=ga.analyze(data,spec,columns,score,engine='REML')
            except (ValueError,TypeError,KeyError,np.linalg.LinAlgError)as exc:st.error(str(exc))
        result=st.session_state.get('gt_structured_result')
        if result:
            displayed(result)
            st.caption(result['method'])
            st.dataframe(result['variance']);st.dataframe(result['diagnostics'])
            if result['d'].empty:st.warning(text('withheld'))
            else:
                st.dataframe(result['g']);st.dataframe(result['errors']);st.dataframe(result['d'])
            # Same academic report and exports as the original G screen.
            from ui.generalizability_view import exports
            tables,files,report=exports(result,.8,ga.design_tables(result,.8))
            st.text(report)
            st.download_button('XLSX indir',files['G_D.xlsx'],'G_structured.xlsx',key='gt_structured_xlsx',on_click='ignore')
            st.download_button('ZIP (CSV/XLSX/PNG/rapor)',_zip(files),'G_structured.zip',key='gt_structured_zip',on_click='ignore')
