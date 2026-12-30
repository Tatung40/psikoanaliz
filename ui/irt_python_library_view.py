"""Nine explicit Python mirt model routes sharing verified result reporting."""
import hashlib
from ui.p_display import apa_p_frame
import numpy as np
import pandas as pd
import streamlit as st
from core.irt_python_mirt_adapter import fit_python_mirt
from core.reproducible import displayed as record_displayed
from core.irt_python_mirt_report import MODELS,BINARY,build_report
from core.irt_b14 import prepare_polytomous
from reports.irt_b14_report import safe_frame
from core.irt_person_abilities import person_abilities
from core.irt_binary_persons import binary_person_abilities,SCORING_VERSION
from ui.irt_solver_controls import solver_controls
from core.irt_rasch_wright import rasch_wright_tables,wright_figure,wright_exports
from core.irt_library_diagnostics import library_itemfit
from ui.irt_person_options import MASK_DECLARED,replaced_note


def _data_fingerprint(frame):
    """Order-sensitive digest of actual data, columns, index and dtype."""
    hashes=pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes()
    info=repr((tuple(frame.columns),tuple(map(str,frame.dtypes)),frame.shape)).encode('utf-8')
    return hashlib.sha256(info+hashes).hexdigest()


def _csv(frame):return safe_frame(frame).to_csv(index=False).encode('utf-8-sig')


def _person_table(saved, responses, model, identifiers=None, method='EAP', *, score_weights=None):
    """Session-local derived scores; person controls never enter the item-fit key."""
    key=(saved['key'],SCORING_VERSION,model,method,id(saved['outcome'].fit))
    if model in ("1PL","2PL","3PL","4PL"):
        key+=(repr(list(identifiers) if identifiers is not None else None),
              hashlib.sha256(np.asarray(responses,float).tobytes()).hexdigest())
    if model in ('GRM','PCM','GPCM','NRM'):
        from core.polytomous_observed_uncertainty import digest
        key+=(digest(),repr(list(identifiers) if identifiers is not None else None),
              hashlib.sha256(np.asarray(responses,float).tobytes()).hexdigest())
    if model in ('GRM','PCM','GPCM','NRM') and method!='EAP':
        from core.irt_polytomous_modal_completion import SCORING_VERSION as poly_version
        key+=(poly_version,)
    if model=='NRM' and method=='EAPsum':
        from core.irt_nominal_total import fingerprint
        key+=('nominal-weighted-total',fingerprint(),repr(np.asarray(score_weights).tolist()),repr(list(identifiers)if identifiers is not None else None),hashlib.sha256(np.asarray(responses,float).tobytes()).hexdigest())
    options=saved.get('person_options') or {}  # opt-in choices of this page; shared by every person export
    if options.get('mask_declared'):key+=('mask-declared',)
    if options.get('modes'):
        from core.irt_person_modes import VERSION as modes_version
        key+=(modes_version,)
    cache=st.session_state.setdefault('python_mirt_person_scores',{})
    sources=st.session_state.setdefault('python_mirt_person_score_sources',{})
    from core.reproducible import _ACTIVE
    current=_ACTIVE.get()
    for stale in tuple(cache):
        if stale[:3]==key[:3] and (len(stale)<5 or stale[4]!=key[4]):
            cache.pop(stale,None);sources.pop(stale,None)
    if key in cache:
        from core.reproducible import restore_cached_producer
        source,_=sources.get(key,(None,()))
        if current is None or restore_cached_producer(cache[key],source):
            return cache[key]
        # An orphan or edited derived table is not a replay dependency. Re-score
        # from the existing fitted outcome; never re-run item calibration.
        cache.pop(key,None)
        sources.pop(key,None)
    if model=='NRM' and method=='EAPsum':
        from core.reproducible import public_call
        people=public_call('core.irt_nominal_total','person_scores',saved['outcome'],responses,score_weights=np.asarray(score_weights,float),identifiers=identifiers)
    elif method=='EAP' and getattr(saved['outcome'],'masked_profile',None):
        from core.reproducible import public_call
        people=public_call('core.irt_masked_univariate','observed_EAP',saved['outcome'],responses,identifiers=identifiers)
    elif method=='EAP':
        try:
            people=binary_person_abilities(saved['outcome'],responses,identifiers=identifiers)
        except ValueError as error:
            if not str(error).startswith('Kişi quadrature denetimi geçmedi: GH241'):raise
            from core.reproducible import public_call
            people=public_call('core.irt_binary_modes' if model in BINARY else 'core.irt_exact_eap','posterior_scores',saved['outcome'],responses,identifiers=identifiers)
    else:
        from core.reproducible import public_call
        module='core.irt_polytomous_methods' if model in ('GRM','PCM','GPCM','NRM') else 'core.irt_binary_methods'
        profile = getattr(saved['outcome'], 'masked_profile', None) or {}
        completed = method in ('MAP', 'MLE') or (method == 'WLE' and (
            profile.get('natural') or (model == '3PL' and profile.get('solver') and saved['outcome'].estimation == 'ML')))
        if module=='core.irt_binary_methods' and completed:
            module='core.irt_modal_completion'
        elif module=='core.irt_polytomous_methods' and completed:
            module='core.irt_polytomous_modal_completion'
        people=public_call(module,'person_scores',saved['outcome'],responses,
                          method=method,identifiers=identifiers,**(dict(noninformative_mask_declared=True) if options.get('mask_declared') else {}))
        if model in ('1PL','2PL','3PL','4PL') and method in ('MLE','MAP','WLE'):
            people=public_call('core.irt_binary_modes','verified',people,saved['outcome'],responses,method)
    if options.get('modes'):
        from core.reproducible import public_call
        people=public_call('core.irt_person_modes','attach',people,saved['outcome'],responses,method)
    cache[key]=people
    sources[key]=(current,())
    return people


def _additional_map(outcome):
    return outcome.model in ('1PL','2PL') and getattr(outcome,'estimation',None)=='MAP'


def _display_scores(saved,x,model,ids,person_method,*,score_weights=None):
    """Use one first-click scoring path for both standard and precision reports."""
    return _person_table(saved,x.to_numpy(),model,ids,person_method,score_weights=score_weights)


def render(data,items=(),id_col=None,group_col=None,model='1PL'):
    if model not in MODELS:st.error('Desteklenmeyen model');return
    st.subheader(f'Python mirt Kütüphanesi — {model}')
    st.caption('Python mirt 1.2.0 | Sonuç ekranı sürümü: nine-model-report-v2 | Bağımsız bilimsel sertifika veya formel DIF değildir.')
    choices=[c for c in data.columns if c not in (id_col,group_col)]
    cols=st.multiselect('Madde sütunları',choices,default=[c for c in items if c in choices] or choices[:10],key=f'python_mirt_cols_{model}')
    # Display-only controls: never alter calibration or claim unsupported solver settings.
    with st.expander('Çıktılar ve Raporlama Seçenekleri',expanded=False):
        st.caption('Varsayılan: tüm mevcut çıktılar. Seçimler yalnızca görünümü ve dışa aktarımı etkiler; model kalibrasyonunu değiştirmez.')
        output_names={
            'summary':'Model özeti, LogLik, AIC/BIC ve yakınsama',
            'parameters':'Madde parametreleri',
            'persons':('Birey EAP yetenekleri ve posterior SH' if st.session_state.get(f'python_mirt_person_method_{model}','EAP')=='EAP' else 'Birey yetenekleri ve belirsizlik'),
            'curves':'Madde/kategori tepki eğrileri',
            'information':'Madde ve test bilgisi, koşullu SEM',
            'comparison':'Aynı veri üzerinde model karşılaştırması (ML AIC/BIC)',
            'itemfit':'Madde uyumu: Infit, Outfit, S-X²',
        }
        outputs={name:st.checkbox(('Nominal G² (betimsel)' if model=='NRM' and name=='itemfit' else label),value=st.session_state.get(f'python_mirt_output_{model}_{name}',not(model=='NRM' and name=='itemfit' and (len(data),len(cols))!=(300,8))),disabled=model=='NRM' and name=='itemfit' and (len(data),len(cols))!=(300,8),key=f'python_mirt_output_{model}_{name}')
                 for name,label in output_names.items()}
    solver_options=solver_controls(f"python_mirt_solver_{model}",advanced_key=f"python_mirt_solver_advanced_{model}",
                                   n_quadpts=61 if model in BINARY else 21,  # binary default 61 (amendments A2, C3)
                                   **(dict(tol=1e-10,max_iter=50000) if model=='4PL' else {}))  # 4PL: D4-validated
    if model=='NRM':st.caption('Nominal kategoriler için ordinal Infit/Outfit/S-X² sunulmaz.')
    with st.expander('Grafik ve çıktı ayrıntıları',expanded=False):
        st.caption('Varsayılan seçimler mevcut raporun bütün grafiklerini korur. Seçimler hesaplamayı değil yalnızca sunumu etkiler.')
        chart_options={
            'item_info':'Madde bilgi fonksiyonu (IIF)',
            'test_info':'Test bilgi fonksiyonu (TIF)',
            'sem':'Koşullu ölçme standart hatası SEM(θ)',
        }
        charts={name:st.checkbox(label,value=True,key=f'python_mirt_chart_{model}_{name}')
                for name,label in chart_options.items()}
    estimation='ML';categories=None;labels=();multi=False
    common_discrimination=model=='1PL'
    person_method='EAP';score_weights=None
    if model=='1PL':
        profile=st.radio('1PL tanımlaması',['Ortak a','Sabit a = 1'],key='python_mirt_profile_1PL',horizontal=True)
        common_discrimination=profile=='Ortak a'
    if model in ('1PL','2PL'):
        estimation=st.radio('Madde Parametresi Kestirimi',['ML','MAP'],key=f'python_mirt_estimation_{model}',horizontal=True)
    if model in ('1PL','2PL','3PL','4PL'):
        person_method=st.radio('Birey Yetenek Kestirimi',['EAP','MAP','MLE','WLE','EAPsum'],key=f'python_mirt_person_method_{model}',horizontal=True)
    if model in ('GRM','PCM','GPCM'):
        from core.irt_polytomous_methods import supported_methods
        person_method=st.radio('Birey Yetenek Kestirimi',supported_methods(model),key=f'python_mirt_person_method_{model}',horizontal=True)
    if model == 'PCM':
        st.text("Bu modelde a = 1, θ ~ N(0, 1). Yetenek standart sapması 1 olarak sabittir. "
                "Serbest varyanslı PCM ile eşikler ve olabilirlik doğrudan karşılaştırılamaz.")
    if model=='Rasch':st.info('Rasch: a=1; θ~N(0,1). Yerel serbest-σ Rasch ekranından ayrıdır.')
    if model in BINARY:
        from core.irt_binary_usage_policy import evidence_note
        _level,_note=evidence_note(model,common_discrimination=common_discrimination)
        (st.info if _level=='info' else st.warning)(_note)
    if model in ('3PL','4PL'):
        estimation=st.radio('Madde Parametresi Kestirimi',['MAP','ML'],key=f'python_mirt_estimation_{model}',horizontal=True)
        from ui.irt_solver_controls import effective_solver
        solver_options=effective_solver(model,estimation,solver_options)
        st.caption('MAP: kütüphane varsayılan önselleri; mevcut bilimsel kullanım sınırları geçerlidir.')
        multi=st.checkbox('Çoklu başlangıç denetimi (8 deterministik kestirim; en yüksek amaç değeri seçilir)',value=False,
                          key=f'python_mirt_multistart_{model}')
    from ui.presentation import essential
    precision=False
    if model in ("2PL","3PL","4PL") and not multi and cols and not data[cols].isna().any().any():
        from core.irt_observed_binary import COMPLETE,SETTINGS
        if (model,estimation) in COMPLETE:
            precision=st.checkbox("Sayısal hassasiyet seçeneği (EM 500, 1e-4, GH61 ve ortak Newton)",key="binary_precision_"+model)
            if precision:
                st.caption(essential("Bu ayrı çözüm madde parametrelerini, eğriliği ve maddelere koşullu kişi puanlarını verir. Aralık ve model karşılaştırması üretmez."))
    if model in ("GRM","PCM","GPCM","NRM") and cols and not data[cols].isna().any().any():
        precision=st.checkbox("Sayısal hassasiyet seçeneği (EM 500, 1e-4, GH61 ve ortak Newton)",key="poly_precision_"+model)
        if precision:
            st.caption(essential("Bu ayrı çözüm madde parametrelerini, eğriliği ve maddelere koşullu kişi puanlarını verir. Aralık ve model karşılaştırması üretmez."))
    if model=='NRM':
        raw_labels=st.text_input('Nominal kategoriler (kod sırası; başarı sırası değil)',value='A,B,C,D',key='python_mirt_nominal_labels')
        labels=tuple(v.strip().upper() for v in raw_labels.split(','));categories=len(labels)
        from core.irt_polytomous_methods import supported_methods
        from core.irt_nominal_total import available as nominal_total_available
        methods=supported_methods(model)
        if len(data)==500 and len(cols)==8 and len(labels)==len(set(labels))==4 and solver_options==dict(max_iter=1000,tol=1e-8,n_quadpts=61) and nominal_total_available() and st.checkbox('Kategorilere ait anlamlı puanları açıkça tanımlamak istiyorum',key='python_mirt_nominal_score_declared'):
            supplied=st.data_editor(pd.DataFrame(np.nan,index=cols,columns=labels),key='python_mirt_nominal_score_weights')
            candidate=supplied.to_numpy(float)
            if np.array_equal(np.sort(candidate,axis=1),np.tile([0,1,3,4],(8,1))):
                score_weights=candidate;methods=methods+['EAPsum']
            else:st.warning('Her madde için kategori sırasındaki 0, 1, 3 ve 4 puanlarını açıkça girin; boş değerlerden sıra puanı üretilmez.')
        person_method=st.radio('Birey Yetenek Kestirimi',methods,key='python_mirt_person_method_NRM',horizontal=True)
    elif model not in BINARY:
        numeric=data[cols].apply(pd.to_numeric,errors='coerce') if cols else pd.DataFrame()
        maximum=numeric.max().max() if not numeric.empty else 2
        minimum=numeric.min().min() if not numeric.empty else 0
        origin=1 if minimum==1 else 0
        inferred=int(maximum)-origin+1 if pd.notna(maximum) and np.isfinite(maximum) else 3
        categories=int(st.number_input('Kategori sayısı',min_value=3,max_value=20,value=max(3,min(20,inferred)),step=1,key=f'python_mirt_categories_{model}'))
    from ui.irt_person_options import controls as person_controls
    person_options=person_controls(model,person_method,bool(cols) and bool(data[cols].isna().any().any()),model)
    from ui.missing_advisor_view import panel as missing_panel
    if model in ('GRM','PCM','GPCM','NRM') and cols and data[cols].isna().any().any():
        st.info("Eksik yanıtlarda yalnız doğrulanmış ML profili kullanılabilir. Olabilirlik gözlenen yanıtlardan hesaplanır. Atama yapılmaz. Eksikliğin göz ardı edilebilir olduğu varsayılır.")
    elif model in ('1PL','2PL','3PL','4PL') and cols and data[cols].isna().any().any():
        missing_panel(f'MTK: Python mirt {model}',data,cols,key=f'missing_advisor_python_mirt_{model}',
                      observed_note="Desteklenen profillerde yalnız gözlenen yanıtlar kullanılır ve eksikliğin göz ardı edilebilir olduğu varsayılır. Duyarlılık seçenekleri arasında önerilen birincil yöntem yoktur.")
    else:
        missing_panel(f'MTK: Python mirt {model}',data,cols,key=f'missing_advisor_python_mirt_{model}')
    try:
        if len(cols)<3:raise ValueError('En az üç madde seçin.')
        if model in BINARY:
            x=data[cols].apply(pd.to_numeric,errors='raise')
            values=x.to_numpy(float)
            if np.isnan(values).any():
                from core.irt_masked_univariate import _data,resolve
                from core.irt_observed_binary import REGISTERED,SETTINGS
                if model=="4PL" and estimation=="MAP" and values.shape!=REGISTERED["4PL"] and solver_options!=SETTINGS:
                    st.info(essential("Eksik yanıtlı bu 4PL profili için gelişmiş ayarlarda 500 iterasyon, 0.0001 tolerans ve 61 düğüm seçin."))
                _data(values)
                cfg=resolve(model,common_discrimination,estimation,values.shape,solver_options)
                if cfg.get("solver") and multi:
                    raise ValueError("Eksik yanıtlarda çoklu başlangıç kullanılamaz.")
            elif not np.isfinite(values).all() or not x.isin([0,1]).all().all():raise ValueError('Eksiksiz 0/1 yanıtlar gerekli; otomatik atama yapılmadı.')
        else:
            if data[cols].isna().any().any() and model in('PCM','NRM','GRM','GPCM'):
                if model=='NRM':
                    mapping={str(v).strip().upper():i for i,v in enumerate(labels)}
                    if len(mapping)!=len(labels):raise ValueError('Nominal etiketler benzersiz olmalı.')
                    x=data[cols].map(lambda v:np.nan if pd.isna(v)else mapping[str(v).strip().upper()])
                    observed=tuple(labels)
                else:
                    x=data[cols].apply(pd.to_numeric,errors='raise');origin=int(x.min().min())
                    if origin not in(0,1):raise ValueError('Sıralı kodlar0/1 ile başlamalı.')
                    x=x-origin;observed=tuple(str(i)for i in range(origin,origin+categories))
                from core.irt_masked_univariate import _data,resolve
                from core.irt_observed_polytomous import REGISTERED as registered,SETTINGS as numeric_settings
                _data(x.to_numpy(float),categories)
                if x.shape+(categories,)!=registered or solver_options!=dict(max_iter=1000,tol=1e-8,n_quadpts=61):
                    solver_options=dict(numeric_settings)
                    st.caption(essential("Eksik yanıtlı bu veri için gözlenen olabilirlik 500 iterasyon, 0.0001 tolerans ve 61 düğümle ortak Newton çözümüyle hesaplanır. Seçilen çözücü ayarları kullanılmaz."))
                cfg=resolve(model,False,estimation,x.shape,solver_options,categories)
            else:
                x,observed=prepare_polytomous(data[cols],model,categories=labels if model=='NRM' else None)
            if len(observed)!=categories:raise ValueError('Seçilen kategori sayısı gözlenen etiketlerle uyuşmuyor.')
            labels=observed
    except Exception as e:
        st.session_state.pop(f"python_mirt_fit_{model}", None)
        st.error(f'Veri ön kontrolü: {e}');return
    partial=bool(x.isna().any().any())
    if model=='PCM' and estimation=='ML' and categories==4 and x.shape==(500,8) and solver_options==dict(max_iter=1000,tol=1e-8,n_quadpts=61):
        from ui.pcm_coverage_view import declaration as declare_pcm_population
        declare_pcm_population(x.to_numpy())
    if model in ('1PL','2PL') and partial:
        from ui.binary_coverage_view import declaration as declare_binary_population
        declare_binary_population(model,common_discrimination,solver_options,x.to_numpy())
    natural=False
    if estimation=="ML" and model in ("GRM","GPCM","2PL","3PL") and (precision or (partial and cfg.get("solver"))):
        natural=st.checkbox("Kütüphanenin arama sınırları dışında da ara",key="natural_space_"+model)
        if natural:
            st.caption(essential("Model, veri ve olabilirlik değişmez. Eğim 0'dan büyük, eşik ve güçlük her değerde olabilir; 3PL tahmin parametresi 0 ile 1 arasında aranır. Sonuç, ikinci bir başlangıç ve daha ince düğümlerle doğrulanamazsa gösterilmez."))
    trapezoid=False
    if natural and model in ("2PL","3PL"):
        trapezoid=st.checkbox("Hata sınırı kanıtlanmış integral kullan",key="trapezoid_"+model)
        if trapezoid:
            st.caption(essential("61 düğüm yerine yamuk kuralı kullanılır; model, veri ve olabilirlik değişmez. Log-olabilirliğin integral hatası için kanıtlanmış üst sınır 1e-8'dir. Sonuç, ikinci bir başlangıç ve yarı adımla doğrulanamazsa gösterilmez."))
    identity_hash=_data_fingerprint(data[[id_col]]) if id_col in data.columns else None
    key=(identity_hash,tuple(cols),_data_fingerprint(x),categories,tuple(labels),estimation,tuple(sorted(solver_options.items())),'nine-model-report-v2',common_discrimination)+(('multistart',) if multi else ())
    if precision:
        key+=("observed-binary-newton-louis-v1" if model in BINARY else "observed-polytomous-newton-louis-v1",)
    if natural:
        key+=("natural-space",)
    if trapezoid:
        key+=("trapezoid",)
    rule=dict(trapezoid=True) if trapezoid else {}
    if partial or precision:
        from core.irt_masked_univariate import fingerprint as masked_fingerprint
        key+=('observed-response-v1',masked_fingerprint())
    saved=st.session_state.get(f'python_mirt_fit_{model}')
    if saved is not None and (not isinstance(saved,dict) or saved.get('key')!=key):
        st.session_state.pop(f"python_mirt_fit_{model}", None)
        st.info('Veri veya analiz ayarları değişti; eski sonuç temizlendi. Yeniden hesaplayın.')
        saved=None
    pool_key=(_data_fingerprint(x),tuple(cols),tuple(labels),categories,tuple(sorted(solver_options.items())))
    if st.button('Python mirt ile hesapla',key=f'python_mirt_start_{model}'):
        st.session_state.pop(f"python_mirt_fit_{model}", None)
        st.session_state.setdefault('python_mirt_comparison_pool',{}).pop((pool_key,model),None)
        st.session_state.setdefault('python_mirt_lrt_pool',{}).pop((pool_key,model),None)
        try:
            with st.spinner('Python mirt kestirimi çalışıyor'):
                fit_kwargs=dict(model=model,n_categories=categories,estimation=estimation,
                                common_discrimination=common_discrimination)
                fit_kwargs.update(solver_options)
                multistart_result=None
                if precision and model not in BINARY:
                    from core.reproducible import public_call
                    outcome=public_call("core.irt_observed_polytomous","fit_numeric",x.to_numpy(),model,categories,list(cols),natural=natural)
                elif precision:
                    from core.reproducible import public_call
                    outcome=public_call("core.irt_observed_binary","fit_numeric",x.to_numpy(),model,estimation,list(cols),natural=natural,**rule)
                elif multi:
                    from core.reproducible import public_call
                    # 4PL: 8 multistart fits at the D4 setting (tol 1e-10) are too slow for an opt-in diagnostic; they run at
                    # standard precision and the selected fit is labelled outside the certified 4PL solver setting.
                    ms_solver=dict(solver_options,tol=max(solver_options['tol'],1e-4),max_iter=min(solver_options['max_iter'],500)) if model=='4PL' else solver_options
                    if ms_solver is not solver_options:st.caption('4PL çoklu başlangıç: standart hassasiyet (tol 1e-4, max_iter 500); seçilen çözüm sertifikalı 4PL çözücü ayarının (tol ≤ 1e-10) dışındadır.')
                    outcome,ms_table,ms_notes=public_call('core.irt_binary_multistart','multistart',x.to_numpy(),model,estimation,**ms_solver)
                    multistart_result=(ms_table,ms_notes)
                elif partial:
                    from core.reproducible import public_call
                    if cfg.get("solver"):
                        fit_kwargs.update(items=list(cols),natural=natural,**rule)
                    outcome=public_call('core.irt_masked_univariate','fit_partial',x.to_numpy(),**fit_kwargs)
                elif model in ('1PL','2PL') and estimation=='MAP':
                    from core.reproducible import public_call
                    outcome=public_call('core.irt_binary_item_map','fit_binary_item_map',x.to_numpy(),
                                        model=model,common_discrimination=common_discrimination,**solver_options)
                else:outcome=fit_python_mirt(x.to_numpy(),**fit_kwargs)
                refinement=None
                if model=='4PL' and estimation=='ML' and not multi:
                    # Library EM boxes d to [.5,1]; same likelihood refined with d in [0,1] (core/irt_4pl_ml_refine.py).
                    # The opt-in multistart diagnostic keeps its documented EM-start table unchanged.
                    from core.reproducible import public_call
                    outcome,refinement=public_call('core.irt_4pl_ml_refine','refine_outcome',outcome,x.to_numpy())
            saved=dict(key=key,outcome=outcome,multistart=multistart_result,refinement_4pl_ml=refinement,
                       global_calibration_profile={"start":"native default","acceleration":"none","selection":"single fit"} if not multi else None)
            if partial and model=='GPCM' and not cfg.get('solver'):
                saved['global_calibration_profile']={'start':'native default EM endpoint','acceleration':'none','selection':'registered observed-ML joint continuation','refinement':getattr(outcome,'masked_profile',{}).get('joint_refinement')}
            st.session_state[f'python_mirt_fit_{model}']=saved
        except Exception as e:
            saved=None;st.error(f'Kestirim yapılamadı: {e}')
    if saved is None:return
    saved['person_options']=person_options
    record_displayed(saved['outcome'])
    if getattr(saved['outcome'],'numeric_binding',None) is not None:
        ids=data[id_col].tolist() if id_col in data else None
        return _numeric_outputs(saved,x,cols,ids,outputs,person_method)
    if partial and model=='GPCM':
        trace=getattr(saved['outcome'],'masked_profile',{}).get('joint_refinement',{})
        if trace.get('accepted'):
            st.caption(f"GPCM ML: aynı gözlenen olabilirlik ve sınırlar korundu; EM sonrası ortak iyileştirme {trace['iterations']} adım, ΔLogLik +{trace['logLik_gain']:.6g}. Madde eğrilik belirsizliği sınırlı sayısal kapsamda; GA/p kapalı.")
        if person_method=='EAP':st.caption("GPCM EAP ve posterior SS yalnız gözlenen yanıtlara ve kestirilen maddelere koşulludur.")
    if (saved.get('refinement_4pl_ml') or {}).get('accepted'):
        st.caption('4PL ML: kütüphane EM d ≥ .5 sınırı kaldırıldı; aynı olabilirlik d ∈ [0,1] ile L-BFGS-B yöntemiyle iyileştirildi '
                   f"(ΔLogLik +{saved['refinement_4pl_ml']['logLik_gain']:.3f}). EM SH'leri bu noktaya ait olmadığından SH/GA üretilmez. "
                   'R mirt 1.48 sıkı referansı yakınsamadı; eşik uyumu tam sertifika değildir.')
    if saved.get('multistart') is not None:
        ms_table,ms_notes=saved['multistart']
        st.markdown('#### Çoklu başlangıç denetimi')
        from ui.presentation import essential
        for note in ms_notes:st.warning(essential(note))   # data-specific solution-selection result
        if not ms_notes:st.success('Tüm yakınsayan başlangıçlar aynı çözüme ulaştı (amaç farkı ≤ .01, IRF farkı ≤ .02).')
        st.dataframe(ms_table,hide_index=True,use_container_width=True)
        st.download_button('Çoklu başlangıç — CSV',_csv(ms_table),f'{model}_multistart.csv','text/csv',
                           key=f'python_mirt_multistart_csv_{model}',on_click='ignore')
    # A comparison pool is populated only with actual converged ML fits on identical
    # item data and identical category coding. MAP is not compared by ordinary AIC/BIC.
    pool=st.session_state.setdefault('python_mirt_comparison_pool',{})
    lrt_pool=st.session_state.setdefault('python_mirt_lrt_pool',{})
    if model=='4PL':pool.pop((pool_key,model),None)  # unresolved ML maxima are not model-selection evidence
    if estimation=='ML' and model!='4PL':
        try:
            from core.irt_library_diagnostics import library_fit_diagnostics
            diag=library_fit_diagnostics(saved['outcome'].fit)
            if diag['converged'] and all(np.isfinite(float(diag[z])) for z in ('log_likelihood','aic','bic')):
                pool[(pool_key,model)]={'Model':model,'N':len(x),'Madde':len(cols),
                    'LogLik':float(diag['log_likelihood']),'AIC':float(diag['aic']),
                    'BIC':float(diag['bic']),'Parametre':int(diag['n_parameters'])}
        except (ValueError,TypeError,KeyError,AttributeError):
            pool.pop((pool_key,model),None)
    if estimation=='ML' and model in BINARY and not partial:
        try:
            from core.irt_global_fit import comparison_context
            lrt_pool[(pool_key,model)]=comparison_context(saved['outcome'],x.to_numpy())
        except (AttributeError,ValueError,TypeError,KeyError,ImportError,np.linalg.LinAlgError):
            lrt_pool.pop((pool_key,model),None)
    lrt_rows=[]
    if outputs['comparison']:
        st.markdown('### Python model karşılaştırması')
        st.caption('Yalnızca bu oturumda aynı madde verisi, kategori kodlaması ve ML yöntemiyle yakınsamış modeller karşılaştırılır. MAP için klasik AIC/BIC karşılaştırması sunulmaz. Düşük AIC/BIC göreli uyumu gösterir, bilimsel geçerlik kanıtı değildir.')
        compatible=[v for (k,_),v in pool.items() if k==pool_key]
        if estimation!='ML' or model=='4PL':
            st.info('MAP ve doğrulanmamış 4PL ML analizi klasik ML AIC/BIC karşılaştırmasına dahil edilmez.')
        elif len(compatible)<2:
            st.info('Karşılaştırma için aynı veriyle en az iki ML modeli çalıştırın.')
        else:
            comparison=pd.DataFrame(compatible).sort_values(['AIC','Model']).reset_index(drop=True)
            comparison['ΔAIC']=comparison['AIC']-comparison['AIC'].min()
            comparison['ΔBIC']=comparison['BIC']-comparison['BIC'].min()
            # Every pair is reported; unsupported MAP/boundary tests remain NA with a reason.
            from core.irt_global_fit import nested_lrt
            contexts=sorted([v for (k,_),v in lrt_pool.items() if k==pool_key],key=lambda z:z['q'])
            pairs=[nested_lrt(a,b) for i,a in enumerate(contexts) for b in contexts[i+1:]]
            lrt_rows=pairs
            for row in pairs:
                mask=comparison['Model']==row['Üst']
                for name in ('LR','sd','p','Durum','Gerekçe'):
                    comparison.loc[mask,f"LRT {row['Alt']} → {row['Üst']} · {name}"]=row[name]
            if pairs:st.caption('LRT yalnız aynı veri/ölçek/ızgarada içte, tanımlı, düzenli ML sabit/ortak-a 1PL→2PL için asimptotiktir. MAP veya c=0/d=1 sınırlarında Wilks p kapalıdır.')
            st.dataframe(comparison,hide_index=True)
            st.download_button('Model karşılaştırması — CSV',_csv(comparison),'model_comparison.csv',
                               'text/csv',key=f'python_mirt_compare_csv_{model}',on_click='ignore')
    theta=np.linspace(-4,4,161)
    diagnostics=None
    if not partial and model in BINARY and not _additional_map(saved['outcome']) and bool(getattr(saved['outcome'].fit,'converged',False)):
        try:diagnostics=_globalfit(saved,x,model)
        except (AttributeError,ValueError,TypeError,KeyError,ImportError,RuntimeError,np.linalg.LinAlgError) as exc:
            st.warning(f'Küresel uyum doğrulanamadı; p değeri üretilmedi: {exc}')
    report=build_report(saved['outcome'],model=model,items=cols,labels=labels,theta=theta,global_diagnostics=diagnostics)
    if partial:
        report.metadata.update({'Sertifika durumu':'AVAILABLE WITH LIMITED EVIDENCE / observed-response profile','Kullanım durumu':'LIMITED / no inferential certification','Eksik hücre':int(x.isna().sum().sum()),'Tamamen yanıtsız kişi':int(x.isna().all(1).sum()),'Olabilirlik':'Yalnız gözlenen yanıtlar; eksikliğin göz ardı edilebilirliği varsayımı'})
        if 'Kullanım durumu'in report.parameters:report.parameters['Kullanım durumu']='LIMITED / observed response'
    if model in ('1PL','2PL','3PL','4PL'):
        report.metadata['Birey kestirimi']=person_method
        if model=='1PL':report.metadata['1PL tanımlaması']='Ortak a' if common_discrimination else 'Sabit a = 1'
    if model in ('GRM','PCM','GPCM','NRM'):
        report.metadata['Birey kestirimi']=person_method
        if person_options.get('mask_declared'):report.metadata['Eksiklik beyanı']=MASK_DECLARED
    if _additional_map(saved['outcome']):
        report.metadata['Klasik ML model seçimi']='KAPALI (MAP)'
        report.metadata['Madde önseli']='b ~ N(0,2)' if model=='1PL' and not common_discrimination else 'a ~ LogNormal(0,.5); b düz kutu önseli'
        for label in ('AIC','BIC'):
            if label in report.metadata:report.metadata[label+' (MAP noktası; betimsel)']=report.metadata.pop(label)
    if report.metadata['Yakınsama'] is True:pass
    elif report.metadata['Yakınsama'] is False:st.error('Kestirim yakınsamadı. Gösterilen değerler geçicidir; başarılı analiz sayılmaz.')
    else:st.error('Yakınsama durumu doğrulanamadı; sonuç kesinleştirilemez.')
    if lrt_rows and report.global_fit:
        report.global_fit={**report.global_fit,'comparisons':pd.DataFrame(lrt_rows)}
    for warning in report.warnings:st.warning(warning)
    for error in report.errors:st.error(error)
    if outputs['itemfit'] and partial:st.warning('Eksik yanıtlı bu profilde madde uyumu çıkarımı doğrulanmadı; p/GA gösterilmez.')
    if outputs['itemfit'] and not partial:
        st.markdown('### Nominal madde uyumu — G²' if model=='NRM' else '### Madde uyumu — Python mirt itemfit')
        st.caption('Python mirt itemfit: Infit/Outfit betimseldir. S-X² yalnız ikili modellerde; 3PL/4PL ve ortak-serbest-a 1PL için klasik χ² p/karar kapalı. 3PL MAP/N3000/J12 için ayrı etiketli kısıtlı Gauss referansı yalnız doğrulanmış çözücü kapsamında sunulur; kullanıcı DGP’si sertifikalanmaz. 4PL için ayrı standartlaştırılmış artık Q ve kısıtlı referans p yalnız N3000/J12, max_iter=500, tol=1e-4, GH61 profilinde doğrulandı. Varsayılan D4 ayarları (50000/1e-10) değiştirilmez ve yeni Q kapsamı dışındadır; olağan S-X² yerine geçirilmez. Sabit-a 1PL/2PL referans kontrolü genel sertifika değildir. Çok kategorili S-X² kapalıdır.')
        if report.metadata.get('Yakınsama') is not True or report.errors:
            st.warning('Yakınsama veya rapor hatası nedeniyle madde uyumu hesaplanmadı.')
        else:
            try:
                fit_table=_itemfit(saved,x,model)
                fit_frame=safe_frame(fit_table)
                if fit_frame.empty:
                    st.info('Kütüphane bu model için madde uyum tablosu döndürmedi.')
                else:
                    st.dataframe(fit_frame,hide_index=True,use_container_width=True)
                    st.download_button('Madde uyumu — CSV',_csv(fit_frame),f'{model}_itemfit.csv',
                                       'text/csv',key=f'python_mirt_itemfit_csv_{model}',on_click='ignore')
                    if model=='NRM':
                        from core.irt_nominal_fit import export_bundle as nominal_exports
                        nominal_excel,nominal_zip=nominal_exports(fit_table)
                        st.download_button('Nominal madde uyumu — Excel',nominal_excel,'NRM_itemfit.xlsx',key='python_mirt_itemfit_xlsx_NRM',on_click='ignore')
                        st.download_button('Nominal madde uyumu — ZIP',nominal_zip,'NRM_itemfit.zip',key='python_mirt_itemfit_zip_NRM',on_click='ignore')
            except (AttributeError,ValueError,TypeError,KeyError,ImportError,RuntimeError) as exc:
                st.warning(f'Kütüphane madde uyumu hesaplayamadı: {exc}')
    rasch_tables=None
    people=None
    summary=pd.DataFrame([report.metadata])
    if outputs['summary']:
        st.markdown('### Model özeti');st.dataframe(summary,hide_index=True)
    if outputs['summary']:st.download_button('Model özeti — CSV',_csv(summary),f'{model}_summary.csv','text/csv',key=f'python_mirt_summary_csv_{model}',on_click='ignore')
    item_panel=None
    uncertainty_ready=not partial and model in (*BINARY, 'GRM','PCM','GPCM','NRM') and report.metadata.get('Yakınsama') is True and not report.errors
    if (outputs['parameters'] and not report.parameters.empty) or uncertainty_ready:
        item_panel=st.expander('Madde Parametreleri',expanded=False)
        if outputs['parameters'] and not report.parameters.empty:
            with item_panel:
                item_frame=safe_frame(report.parameters)
                item_frame.attrs['title']='Madde Parametreleri'
                st.dataframe(item_frame,hide_index=True)
                st.download_button('Madde parametreleri — CSV',_csv(report.parameters),f'{model}_parameters.csv','text/csv',key=f'python_mirt_parameters_csv_{model}',on_click='ignore')
                st.caption('a: ayırt edicilik; b: güçlük/eşik/adım. c/d: alt/üst asimptot. NRM A/D: kategori eğimi/kesişimi; kategori0 referans. SH/GA bu ortak tabloda üretilmez.')
    if outputs['persons']:st.markdown('### Birey Yetenek Kestirimleri (θ)'+(' — '+person_method if person_method!='EAP' else ''))
    if outputs['persons'] and person_method=='EAP':st.caption('N(0,1) EAP; SH(θ) posterior SS’dir, bilgi SEM’i değildir. '+('mirt.fscores GH61 değerleri, kanıtlanmış hata sınırlı integralle denetlenir; 1e-6’dan fazla sapan değer değiştirilir.' if model=='Rasch' else 'GH241 koşullu posterior, kanıtlanmış hata sınırlı integralle denetlenir; 1e-6’dan fazla sapan değer değiştirilir. Kişi kapsaması NOT CERTIFIED.' if model in ('1PL','2PL','3PL','4PL','GRM','PCM','GPCM','NRM') else '161 noktalı [-4,4] ızgara.'))
    if outputs['persons'] and (report.metadata.get('Yakınsama') is not True or report.errors):
        st.warning('Yakınsama veya rapor hatası nedeniyle kişi kestirimleri kesin sonuç olarak sunulmaz.')
    elif outputs['persons'] and not report.curves.empty:
        try:
            ids=data[id_col].to_numpy(copy=True) if id_col in data.columns else None
            if model=='Rasch':
                rasch_tables=rasch_wright_tables(saved['outcome'],x,item_names=cols,identifiers=ids)
                raw_people=rasch_tables['persons']
                people=pd.DataFrame({'Birey':raw_people.Birey,'Ham puan':x.to_numpy().sum(1),
                    'Yetenek (θ)':raw_people['θ'],'SH (θ)':raw_people['Posterior SD'],'Yöntem':raw_people.get('Yöntem','EAP'),'Model':model})
            elif model in ('1PL','2PL','3PL','4PL','GRM','PCM','GPCM','NRM'):
                # Same fit + same scoring version -> reuse the scored table so a plain rerun keeps the Word cache.
                people=_display_scores(saved,x,model,ids,person_method,score_weights=score_weights)
            else:people=person_abilities(x.to_numpy(),report.curves,model=model,identifiers=ids)
            score_formats={name:st.column_config.NumberColumn(format="%.4f")
                           for name in ("Yetenek (θ)","SH (θ)","Posterior SS (θ)") if name in people}
            st.dataframe(safe_frame(people),hide_index=True,use_container_width=True,column_config=score_formats)
            replaced_note(people)
            st.download_button('Birey yetenekleri — CSV',_csv(people),
                               f'{model}_person_theta.csv','text/csv',
                               key=f'python_mirt_persons_csv_{model}',on_click='ignore')
            import io
            output=io.BytesIO()
            with pd.ExcelWriter(output,engine='openpyxl') as writer:
                safe_frame(people).to_excel(writer,index=False,sheet_name='Birey Yetenekleri')
            st.download_button('Birey yetenekleri — Excel',output.getvalue(),
                               f'{model}_person_theta.xlsx',
                               'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                               key=f'python_mirt_persons_xlsx_{model}',on_click='ignore')
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            st.error(f'Birey yetenek kestirimleri hesaplanamadı: {exc}')
    # Canonical verified Phase2 Wright data; preserve PR73's opt-in UI gate. Conservative scientific gate: Rasch only;
    # other families remain disabled pending model-specific independent validation.
    if model=='Rasch' and report.metadata.get('Yakınsama') is True and not report.errors:
        with st.expander('Wright Map — Rasch (Python mirt)',expanded=False):
            if True:  # computed with the calculation click; no second opt-in click
                try:
                    if rasch_tables is None:
                        rasch_tables=rasch_wright_tables(saved['outcome'],x,item_names=cols,
                            identifiers=data[id_col].to_numpy(copy=True) if id_col in data.columns else None)
                    st.plotly_chart(wright_figure(rasch_tables),use_container_width=True)
                    csv,excel=wright_exports(rasch_tables)
                    for name in ('items','histogram'):st.dataframe(safe_frame(rasch_tables[name]),hide_index=True)
                    for name,blob in csv.items():
                        st.download_button(f'Wright {name} — CSV',blob,f'Rasch_wright_{name}.csv','text/csv',key=f'rasch_wright_{name}',on_click='ignore')
                    st.download_button('Wright tabloları — Excel',excel,'Rasch_wright.xlsx',key='rasch_wright_excel',on_click='ignore')
                except (AttributeError,ValueError,TypeError,ImportError,RuntimeError) as exc:
                    st.warning(f'Python mirt Wright Map üretilemedi: {exc}')
    elif model!='Rasch':
        st.caption('Wright Map: bu model için bağımsız bilimsel doğrulama kapısı henüz açılmadı.')
    if not partial and model in BINARY and report.metadata.get('Yakınsama') is True and not report.errors:
        _binary_extras(saved,report,data,x,cols,id_col,model,rasch_tables,people=people,person_method=person_method,item_panel=item_panel)
    elif not partial and model in ('GRM','PCM','GPCM','NRM') and report.metadata.get('Yakınsama') is True and not report.errors:
        with item_panel:
            _polytomous_inference(saved,report,cols,model,x)
    if not partial:
        from core.equating_link_uncertainty import eligible_packet,fingerprint as linking_fingerprint
        if eligible_packet(saved['outcome']):
            packet_key=(saved['key'],linking_fingerprint())
            if saved.get('sampling_packet',{}).get('key')!=packet_key:
                try:
                    from core.reproducible import public_call
                    value=public_call('core.equating_link_uncertainty','sampling_packet',saved['outcome'],x.to_numpy(),list(cols))
                    saved['sampling_packet']=dict(key=packet_key,value=value)
                except(ValueError,TypeError,KeyError,AttributeError,np.linalg.LinAlgError):saved['sampling_packet']=dict(key=packet_key,value=None)
            packet=saved['sampling_packet']['value']
            if packet is not None:
                record_displayed(packet)
                import json
                st.download_button('ML form kovaryans paketi',json.dumps(packet,ensure_ascii=False).encode(),model+'_ML_form.json','application/json',key='sampling_packet_'+model,on_click='ignore')
    if model=='PCM' and report.metadata.get('Yakınsama') is True and not report.errors:
        from ui.pcm_coverage_view import render as render_pcm_coverage
        render_pcm_coverage(saved,x.to_numpy(),cols)
    if model in ('1PL','2PL') and partial and getattr(saved.get('outcome'),'fit',None) is not None and saved['outcome'].fit.converged:
        from ui.binary_coverage_view import render as render_binary_coverage
        render_binary_coverage(saved,x.to_numpy(),cols)
    _charts(report,outputs,charts,cols,model)
    if partial:_masked_outputs(saved,report,x,cols,people if outputs['persons']else None,person_method,data[id_col].tolist()if id_col in data else None)
    else:_academic_word(saved,model,cols,report.global_fit,people=people if outputs['persons'] else None,person_method=person_method)


    if outputs['persons'] and not partial:
        _independent_person_view(saved,report,data,cols,id_col,model)

def _globalfit(saved,x,model):
    """Data/coefficients/settings/proof-bound diagnostic cache, never refits calibration."""
    from core.irt_global_fit import global_fit,cache_fingerprint
    cache=st.session_state.setdefault('python_mirt_global_fit',{})
    out=saved['outcome']
    import secrets
    seed=saved.setdefault('global_reference_seed',[secrets.randbits(32) for _ in range(4)])
    key=(saved['key'],_data_fingerprint(x),_data_fingerprint(out.fit.coef()),
         repr(sorted(out.solver_settings.items())),out.estimation,cache_fingerprint(),tuple(seed),repr(saved.get('global_calibration_profile')))
    entry=cache.get(model)
    if not entry or entry['key']!=key:
        value=global_fit(out,x,seed=seed,calibration_profile=saved.get('global_calibration_profile'))
        entry=cache[model]={'key':key,'value':value}
    record_displayed(entry['value']['table'],entry['value']['residuals'])
    return entry['value']


def _polytomous_inference(saved,report,cols,model,x):
    """Shared polytomous SE/CI result: one table feeds screen, CSV and XLSX/ZIP (cached per fit key)."""
    from core.polytomous_inference import parameter_table,export_bundle,_cache_key
    from core.polytomous_observed_uncertainty import covariance_table,digest
    from core.reproducible import public_call
    from ui.i18n import current
    from ui.poly_exports import localized,scope
    store=st.session_state.setdefault('python_mirt_poly_inference',{})
    entry=store.get(model)
    out=saved['outcome']
    fit=out.fit
    key=(saved.get('key'),_cache_key(out,cols),_data_fingerprint(x),digest(),
         hashlib.sha256(np.asarray(fit.vcov,float).tobytes()).hexdigest(),
         fit.log_likelihood,fit.n_parameters,repr(fit.model.free_parameter_masks),
         repr(getattr(fit,'latent_mean',None)),repr(getattr(fit,'latent_covariance',None)),report.metadata.get('Birey kestirimi','EAP'))
    if not entry or entry['key']!=key:
        # Keep the registered Batch3 and P4-C1 producers for their exact scopes.
        if (len(x),len(cols),out.n_categories)==(300,8,4) and out.solver_settings==dict(max_iter=5000,tol=1e-8,n_quadpts=61):
            table,reason=parameter_table(out,cols)
            covariance=covariance_table(out,cols)
            code="BATCH3"
        else:
            value=public_call("core.polytomous_observed_uncertainty","review",out,x.to_numpy(),list(cols))
            table,reason,covariance,code=(value[k] for k in ("table","reason","covariance","code"))
        files=export_bundle(safe_frame(table),report,covariance=safe_frame(covariance) if covariance is not None else None) if table is not None else None
        entry=store[model]={'key':key,'table':table,'reason':reason,'files':files,'covariance':covariance,'code':code}
    if entry['table'] is None:st.info(entry['reason']);return
    st.markdown('#### Madde parametreleri ve standart hatalar' if entry.get('covariance') is not None
                else '#### Madde parametresi SH ve %95 Wald güven aralığı')
    record_displayed(entry['table'])
    st.dataframe(safe_frame(entry['table']),hide_index=True,use_container_width=True)
    if entry.get('covariance') is not None:
        st.caption('Güven aralıkları bu analiz kapsamında raporlanmaz.')
        st.markdown('#### Madde parametrelerinin kovaryans matrisi')
        record_displayed(entry['covariance'])
        st.dataframe(safe_frame(entry['covariance']),hide_index=True,use_container_width=True)
    elif entry['reason']:
        st.info(entry['reason'])
    else:
        st.caption('Güven aralıkları yalnız kayıtlı tasarım için geçerlidir.')
    st.download_button('Parametre SH/GA — CSV',_csv(entry['table']),f'{model}_parameter_se_ci.csv','text/csv',key=f'python_mirt_poly_ci_csv_{model}',on_click='ignore')
    excel,archive=entry['files']
    locale=current()
    if entry.get('locale')!=locale:
        entry['zip']=localized(archive,locale,scope(locale,entry['code']))
        entry['locale']=locale
    archive=entry['zip']
    st.download_button('Parametre SH/GA — Excel',excel,f'{model}_parameter_se_ci.xlsx',key=f'python_mirt_poly_ci_xlsx_{model}',on_click='ignore')
    st.download_button('Parametre SH/GA — ZIP',archive,f'{model}_parameter_se_ci.zip',key=f'python_mirt_poly_ci_zip_{model}',on_click='ignore')


def _binary_extras(saved,report,data,x,cols,id_col,model,rasch_tables,*,people=None,person_method='EAP',item_panel=None):
    """B13 output types on the library route: parameter SE/CI, eight charts as 300 dpi PNG, report bundle."""
    from core.irt_binary_inference import parameter_inference,STATUS
    from reports.irt_binary_report import kinds,png_bytes,bundle
    with st.expander('Grafikler ve rapor paketi',expanded=False):
        store=st.session_state.setdefault('python_mirt_bundle',{})
        entry=store.get(model)
        bundle_key=(saved['key'],SCORING_VERSION,person_method) if model in ('1PL','2PL','3PL','4PL','GRM','PCM','GPCM','NRM') else saved['key']
        if model=='NRM' and person_method=='EAPsum':
            from core.irt_nominal_total import fingerprint as nominal_fingerprint
            bundle_key+=('nominal-weighted-total',nominal_fingerprint(),_data_fingerprint(people)if people is not None else None)
        if _additional_map(saved['outcome']):
            from core.irt_binary_map_curvature import cache_fingerprint as map_fingerprint
            bundle_key+=('map-curvature-v1',map_fingerprint())
        fit_identity=id(saved['outcome'].fit)
        global_proof=(st.session_state.get('python_mirt_global_fit',{}).get(model,{}).get('key'),
                      _data_fingerprint(report.global_fit['comparisons']) if 'comparisons' in report.global_fit else None)
        itemfit_proof=None
        if model=='3PL':
            from core.irt_sx2_scoped import cache_fingerprint
            itemfit_proof=('p3-constrained-gaussian-v1',cache_fingerprint())
        elif model=='4PL':
            from core.irt_4pl_itemfit import cache_fingerprint as fingerprint4
            itemfit_proof=('4pl-standardized-gaussian-v1',fingerprint4())
        try:
          if itemfit_proof is not None:
            itemfit_proof+=(_data_fingerprint(saved['outcome'].fit.coef()),tuple(saved.get('p3_reference_seed',[])))
          if entry and entry['key']==bundle_key and entry.get('fit_identity')==fit_identity and entry.get('itemfit_proof')==itemfit_proof and entry.get('global_proof')==global_proof:
            persons,inference,reason=entry['persons'],entry['inference'],entry['reason']
            onestep,onestep_reason=entry.get('onestep'),entry.get('onestep_reason')
            record_displayed(*[v for v in (persons,inference,onestep) if v is not None])  # link cached values to their producers
          else:
            ids=data[id_col].to_numpy(copy=True) if id_col in data.columns else None
            if model=='Rasch':
                tables=rasch_tables or rasch_wright_tables(saved['outcome'],x,item_names=cols,identifiers=ids)
                persons=pd.DataFrame({'Birey':tables['persons'].Birey,'Ham puan':x.to_numpy().sum(1),
                    'Yetenek (θ)':tables['persons']['θ'],'SH (θ)':tables['persons']['Posterior SD']})
            elif model in ('1PL','2PL','3PL','4PL','GRM','PCM','GPCM','NRM'):persons=people if people is not None else _person_table(saved,x.to_numpy(),model,ids,person_method)
            else:persons=person_abilities(x.to_numpy(),report.curves,model=model,identifiers=ids)
            if _additional_map(saved['outcome']):
                from core.irt_binary_map_curvature import curvature_table
                inference,reason=curvature_table(saved['outcome'],cols)
            elif getattr(saved['outcome'].fit,'vcov',None) is None or getattr(saved['outcome'].fit,'vcov_labels',None) is None:
                inference,reason=None,'Kovaryans bulunmadığından madde SH/GA gösterilmez.'
            else:inference,reason=parameter_inference(saved['outcome'].fit,model,cols,getattr(saved['outcome'],'estimation',None))
            onestep,onestep_reason=None,None
            if model in ('3PL','4PL'):
                from core.irt_binary_onestep import onestep_intervals
                onestep,onestep_reason=onestep_intervals(saved['outcome'],cols)
            itemfit=None
            try:
                itemfit=safe_frame(_itemfit(saved,x,model))
            except (AttributeError,ValueError,TypeError,KeyError,ImportError,RuntimeError):
                itemfit=None
            if itemfit_proof is not None:
                itemfit_proof=(*itemfit_proof[:-1],tuple(saved.get('p3_reference_seed',[])))
            entry=store[model]={'key':bundle_key,'fit_identity':fit_identity,'itemfit_proof':itemfit_proof,'global_proof':global_proof,'itemfit':itemfit,'persons':persons,'inference':inference,'reason':reason,
                                'onestep':onestep,'onestep_reason':onestep_reason,
                                'files':bundle(report,persons,inference,reason,itemfit,onestep=onestep)}
        except (AttributeError,ValueError,TypeError,KeyError,ImportError,RuntimeError) as exc:
            st.warning(f'Ek çıktılar üretilemedi: {exc}');return
        from contextlib import nullcontext
        with item_panel if item_panel is not None else nullcontext():
            st.markdown('#### Madde posterior eğrilik SS' if _additional_map(saved['outcome']) else '#### Madde parametresi SH ve %95 Wald güven aralığı')
            if inference is None:st.info(reason)
            else:
                st.dataframe(apa_p_frame(safe_frame(inference)),hide_index=True,use_container_width=True)
                st.download_button('Parametre SH/GA — CSV',_csv(inference),f'{model}_parameter_se_ci.csv','text/csv',
                                   key=f'python_mirt_se_csv_{model}',on_click='ignore')
            st.caption(reason if _additional_map(saved['outcome']) else STATUS)
            if model in ('3PL','4PL'):
                from core.irt_binary_onestep import METHOD,SCOPE
                st.markdown('#### Frekansçı %95 GA — tek adımlı önsel-yanlılık düzeltmesi (MAP kestirimi değişmez)')
                if onestep is None:st.info(onestep_reason or 'Tek adımlı GA üretilmedi.')
                else:
                    st.dataframe(safe_frame(onestep.drop(columns=['Yöntem','Kapsam','Bilimsel durum'])),hide_index=True,use_container_width=True)
                    st.download_button('Tek adımlı GA — CSV',_csv(onestep),f'{model}_parameter_onestep_ci.csv','text/csv',
                                       key=f'python_mirt_onestep_csv_{model}',on_click='ignore')
                if model=='4PL' and onestep is not None:
                    skey=('score_sets',bundle_key,fit_identity)
                    cache=st.session_state.setdefault('python_mirt_4pl_score_sets',{})
                    if skey not in cache and st.button('4PL c/d güven kümeleri — C(α) skor ters çevirme (gelişmiş, ~25 sn)',key='python_mirt_4pl_score_sets_btn'):
                        from core.irt_4pl_score_sets import score_set_table
                        with st.spinner('C(α) güven kümeleri hesaplanıyor...'):
                            cache[skey]=score_set_table(saved['outcome'],x.to_numpy(dtype=int),cols)
                    if skey in cache:
                        sets_table,sets_reason=cache[skey]
                        if sets_table is None:st.info(sets_reason)
                        else:
                            sets_key=_data_fingerprint(sets_table)
                            if entry.get('score_sets_fingerprint')!=sets_key:
                                entry['files']=bundle(report,persons,inference,reason,entry.get('itemfit'),onestep=onestep,score_sets=sets_table)
                                entry['score_sets_fingerprint']=sets_key
                            record_displayed(sets_table)
                            st.dataframe(safe_frame(sets_table.drop(columns=['Yöntem','Kapsam'])),hide_index=True,use_container_width=True)
                            st.download_button('4PL c/d güven kümeleri — CSV',_csv(sets_table),'4PL_cd_score_sets.csv','text/csv',
                                               key='python_mirt_4pl_score_sets_csv',on_click='ignore')
                            st.caption('Küme boş, parçalı veya tüm kutu olabilir; tüm-kutu kümeler bilgi vermez. MAP kestirimi değişmez.')
                st.caption(f'{METHOD}. {SCOPE} Aralık gerçek parametreyi hedefler; merkezi MAP değildir. Gösterilen SH tek-adım '
                           'kestiricisinindir, MAP örnekleme SH’si değildir. 4PL a/b aralıkları geçerli fakat çok geniştir; 4PL c/d için tek-adım Wald GA '
                           'NOT CERTIFIED; doğrulanmış C(α) güven kümeleri ayrı düğmeyle üretilir.')
        kind=st.selectbox('Grafik',kinds(model,global_fit=bool(report.global_fit)),key=f'python_mirt_extra_kind_{model}')
        chosen=None
        if kind in ('ICC','IIC'):
            chosen=st.multiselect('Maddeler',cols,default=cols[:8],key=f'python_mirt_extra_items_{model}') or cols[:1]
        image=png_bytes(report,persons,kind,chosen)
        st.image(image,use_container_width=True)
        st.download_button('PNG indir (300 dpi)',image,f'{model}_{kind}.png','image/png',
                           key=f'python_mirt_extra_png_{model}',on_click='ignore')
        if kind=='Wright haritası' and model not in ('Rasch','1PL','2PL'):
            st.caption('3PL/4PL: b ortak θ ölçeğindedir ancak P = .5 noktası değildir; harita betimseldir.')
        if entry and entry['key']==bundle_key and entry.get('fit_identity')==fit_identity:
            xlsx,archive=entry['files']
            st.download_button('Excel — tüm tablolar',xlsx,f'{model}_rapor.xlsx',
                               'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                               key=f'python_mirt_bundle_xlsx_{model}',on_click='ignore')
            st.download_button('ZIP — rapor paketi',archive,f'{model}_rapor.zip','application/zip',
                               key=f'python_mirt_bundle_zip_{model}',on_click='ignore')

    return persons


def _charts(report,outputs,charts,cols,model):
    if report.curves.empty:return
    if not outputs['curves'] and not outputs['information']:return
    # Render server-side PNG charts: avoids mobile Safari dynamic Plotly module imports.
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    selected=st.selectbox('Grafik maddesi',cols,key=f'python_mirt_plot_item_{model}')
    shown=report.curves[report.curves.Madde==str(selected)]
    if model in BINARY:shown=shown[shown.Kategori=='1']
    if outputs['curves']:
        fig,ax=plt.subplots(figsize=(7,4))
        for category,group in shown.groupby('Kategori',sort=False):
            ax.plot(group['Theta'],group['Olasılık'],label=f'Kategori {category}')
        ax.set(title='ICC — Madde tepki olasılığı' if model in BINARY else 'Kategori tepki eğrileri',
               xlabel='Theta',ylabel='Olasılık',ylim=(0,1))
        ax.grid(alpha=.2)
        if len(shown['Kategori'].unique())>1:ax.legend()
        fig.tight_layout()
        try:st.pyplot(fig,use_container_width=True)
        finally:plt.close(fig)
        st.download_button('Tüm tepki eğrileri — CSV',_csv(report.curves),f'{model}_curves.csv','text/csv',key=f'python_mirt_curves_csv_{model}',on_click='ignore')
    if not outputs['information'] or report.information.empty:return
    info=report.information
    for chart_key,title,col in [('item_info','Madde bilgi fonksiyonu',f'I_{selected}'),('test_info','Test bilgi fonksiyonu','Test bilgisi'),('sem','Koşullu standart hata','SEM(θ)')]:
        if not charts[chart_key]:continue
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot(info['θ'],info[col])
        ax.set(title=title,xlabel='Theta',ylabel=col)
        ax.grid(alpha=.2)
        fig.tight_layout()
        try:st.pyplot(fig,use_container_width=True)
        finally:plt.close(fig)
    st.caption('SEM(θ)=1/√I_test(θ), parametre standart hatası veya kişi posterior SS değildir.')
    st.download_button('Madde/test bilgisi ve SEM — CSV',_csv(info),f'{model}_information.csv','text/csv',key=f'python_mirt_information_csv_{model}',on_click='ignore')


def _academic_word(saved,model,cols,global_diagnostics=None,*,people=None,person_method='EAP'):
    """2PL academic Word report after all results; built once per fit (reports.irt_2pl_academic_docx)."""
    if model!='2PL':return
    st.divider()
    st.markdown('### 📄 Akademik 2PL Raporu')
    store=st.session_state.setdefault('python_mirt_2pl_word',{})
    from reports.academic_docx import REPORT_STANDARD_VERSION
    global_key=(_data_fingerprint(global_diagnostics["table"]),_data_fingerprint(global_diagnostics["comparisons"]) if "comparisons" in global_diagnostics else None) if global_diagnostics else None
    person_key=(person_method,_data_fingerprint(people) if people is not None else None)
    from core.irt_binary_map_curvature import cache_fingerprint as curvature_fingerprint
    curvature_key=curvature_fingerprint() if getattr(saved["outcome"],"estimation",None)=="MAP" else None
    if store.get('key')!=saved['key'] or store.get('standard')!=REPORT_STANDARD_VERSION or store.get('global_key')!=global_key or store.get('person_key')!=person_key or store.get('curvature_key')!=curvature_key:
        try:
            from reports.irt_2pl_academic_docx import export_2pl_docx
            store.clear();store.update(key=saved['key'],standard=REPORT_STANDARD_VERSION,global_key=global_key,person_key=person_key,curvature_key=curvature_key,docx=export_2pl_docx(saved['outcome'],list(cols),persons=people,person_method=person_method,**({'global_diagnostics':global_diagnostics} if global_diagnostics else {})),error=None)
        except Exception as exc:
            store.clear();store.update(key=saved['key'],standard=REPORT_STANDARD_VERSION,global_key=global_key,person_key=person_key,curvature_key=curvature_key,docx=None,error=f'{type(exc).__name__}: {exc}')
    if store['docx'] is None:
        st.error('Akademik 2PL Word raporu hazırlanamadı.');st.caption(f"Teknik ayrıntı: {store['error']}");return
    st.download_button('📄 Akademik 2PL Raporu — Word İndir',store['docx'],'python_mirt_2pl_akademik_rapor.docx',
                       'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                       key='python_mirt_2pl_academic_word',on_click='ignore')


def _independent_person_view(saved,report,data,cols,id_col,model):
    """Held-out workflow; in-sample estimates never acquire the new certificate."""
    from core.irt_binary_patterns import independent_person_scope,score_independent_persons,METHOD_VERSION
    if not independent_person_scope(saved['outcome']) or id_col not in data.columns:return
    st.subheader('Bağımsız örneklem: kişi puanları ve aralıkları')
    st.caption('Yalnız referans N3000/J12 MAP/GH61 koşulları. Kalibrasyon verisindeki kişilere bu aralık sertifikası uygulanmaz.')
    uploaded=st.file_uploader('Kalibrasyondan bağımsız kişi verisi (aynı madde ve kimlik sütunları)',
                              type=['csv','xlsx'],key=f'python_mirt_holdout_file_{model}')
    declared=st.checkbox('Bu dosya kalibrasyondan bağımsız farklı bireyler içerir.',
                         key=f'python_mirt_holdout_declared_{model}')
    cache_name=f'python_mirt_holdout_result_{model}'
    if uploaded is None or not declared:
        st.session_state.pop(cache_name,None);return
    payload=uploaded.getvalue()
    key=(saved['key'],hashlib.sha256(payload).hexdigest(),uploaded.name.lower(),_data_fingerprint(data[[id_col]]),str(id_col),tuple(cols),METHOD_VERSION,declared)
    if st.session_state.get(cache_name,{}).get('key')!=key:st.session_state.pop(cache_name,None)
    if st.button('Bağımsız bireyleri puanla',key=f'python_mirt_holdout_run_{model}'):
        try:
            import io
            import pandas as pd
            held=(pd.read_excel(io.BytesIO(payload),dtype={id_col:str}) if uploaded.name.lower().endswith('.xlsx')
                  else pd.read_csv(io.BytesIO(payload),dtype={id_col:str}))
            if id_col not in held or any(c not in held for c in cols):raise ValueError('Kimlik veya madde sütunları eksik.')
            x=held[list(cols)].apply(pd.to_numeric,errors='raise').to_numpy()
            people=score_independent_persons(saved['outcome'],x,held[id_col].tolist(),
                         data[id_col].tolist(),independence_declared=declared)
            from reports.irt_binary_report import bundle
            excel,archive=bundle(report,people,None,'Bu paket bağımsız kişi çıkarımını raporlar; parametre SE/GA doğrulaması değildir.')
            st.session_state[cache_name]={'key':key,'people':people,'excel':excel,'zip':archive}
        except (ValueError,TypeError,KeyError,ImportError) as exc:
            st.session_state.pop(cache_name,None);st.error(f'Bağımsız kişi analizi yapılamadı: {exc}')
    result=st.session_state.get(cache_name)
    if not result or result['key']!=key:return
    st.warning('Posterior aralık Bayesçidir: sabit θ ve uçlarda %95 sıklıkçı kapsama garantisi vermez. Skor aralığı farklı, madde kestirimlerine koşullu bir güven kümesidir; ±∞ veya boş küme mümkün. Doğrulama yalnız kayıtlı madde düzeni, θ=-4..4 (21 nokta) ve N(0,1) kuyruk ortalamaları içindir; J30 doğrulanmadı.')
    st.dataframe(safe_frame(result['people']),hide_index=True,use_container_width=True)
    st.download_button(f'{model} bağımsız kişi puanları — CSV',_csv(result['people']),
                       f'{model}_independent_persons.csv','text/csv',key=f'python_mirt_holdout_csv_{model}',on_click='ignore')
    st.download_button(f'{model} bağımsız kişi raporu — XLSX',result['excel'],
                       f'{model}_independent_persons.xlsx',key=f'python_mirt_holdout_xlsx_{model}',on_click='ignore')
    st.download_button(f'{model} bağımsız kişi paketi — ZIP',result['zip'],
                       f'{model}_independent_persons.zip','application/zip',key=f'python_mirt_holdout_zip_{model}',on_click='ignore')


def _itemfit(saved,x,model):
    """Session-local cache follows actual responses, fitted coefficients and method."""
    outcome=saved['outcome']
    if model=='NRM':
        from core.irt_nominal_fit import itemfit_table
        return itemfit_table(outcome,x.to_numpy(),item_names=list(x.columns))
    if _additional_map(outcome):
        from core.reproducible import public_call
        return public_call('reports.irt_binary_report','descriptive_map_itemfit',outcome,x.to_numpy(dtype=int))
    scoped=(model in ('3PL','4PL') and saved.get('multistart') is None and getattr(outcome,'estimation',None)=='MAP'
            and (getattr(outcome,'n_persons',None),getattr(outcome,'n_items',None))==(3000,12)
            and getattr(outcome,'solver_settings',{})==dict(max_iter=500,tol=1e-4,n_quadpts=61))
    if not scoped:return library_itemfit(outcome.fit,x.to_numpy(dtype=int),model=model)
    if _data_fingerprint(x)!=saved['key'][2]:
        raise ValueError('Kalibrasyon verisi değişti; eski madde uyumu kullanılmaz. Yeniden kestirin.')
    from core.irt_sx2_scoped import cache_fingerprint
    version,proof='p3-constrained-gaussian-v1',cache_fingerprint()
    if model=='4PL':
        from core.irt_4pl_itemfit import cache_fingerprint as fingerprint4
        version,proof='4pl-standardized-gaussian-v1',fingerprint4()
    key=(_data_fingerprint(x),_data_fingerprint(outcome.fit.coef()),saved['key'],version,proof)
    cached=saved.get('p3_itemfit')
    if cached and cached['key']==key:
        record_displayed(cached['frame'])
        return cached['frame']
    if 'p3_reference_seed' not in saved:
        # Independent analysis randomization, recorded in the API recipe and every
        # export; held constant through reruns. No user-data-derived random seed.
        saved['p3_reference_seed']=np.random.SeedSequence().generate_state(4).tolist()
    table=library_itemfit(outcome.fit,x.to_numpy(dtype=int),model=model,
        inference_context=outcome,reference_seed=saved['p3_reference_seed'])
    saved['p3_itemfit']={'key':key,'frame':table}
    return table

def _masked_outputs(saved,report,x,cols,people,method,identifiers):
    from core.reproducible import public_call,restore_cached_producer,_ACTIVE,displayed
    from core.irt_masked_univariate import fingerprint
    key=(saved['key'],fingerprint());cached=saved.get('masked_curvature');current=_ACTIVE.get()
    if cached is None or cached['key']!=key or(current is not None and not restore_cached_producer(cached['result'],cached.get('recorder'))):
        try:
            value=public_call('core.irt_masked_univariate','curvature',saved['outcome'],x.to_numpy(),list(cols))
            cached=dict(key=key,result=value,recorder=current);saved['masked_curvature']=cached
        except (ValueError,TypeError,KeyError,AttributeError,np.linalg.LinAlgError)as exc:
            cached=dict(key=key,result=dict(tables={},metadata={'Belirsizlik':'WITHHELD','Neden':str(exc)}),recorder=None)
    derived=cached['result']
    if derived['metadata'].get('Neden'):
        from ui.presentation import essential
        st.warning(essential(derived['metadata']['Neden']))   # otherwise the text gate hides why uncertainty is missing
    elif 'Parametre_SH_GA' in derived['tables']:
        st.info(derived['metadata']['Belirsizlik'])
    from ui.i18n import current
    from ui.poly_exports import localized
    for name,frame in derived['tables'].items():
        if report.model in ("GRM","GPCM","NRM","PCM"):
            st.markdown("### "+name)
        displayed(frame);st.dataframe(frame,hide_index=True)
        st.download_button(name+' — CSV',_csv(frame),report.model+'_'+name+'.csv','text/csv',key='masked_'+name+'_'+report.model,on_click='ignore')
    if not getattr(saved["outcome"],"numeric_binding",None):st.warning('PCM N500/J8/C4/ML için kayıtlı tam veri ve (satır+2×madde)%17 maskesinde, bağımsız popülasyon beyanı ve tüm kapılar sağlanırsa ayrı PCM kapsam aralıkları kullanılabilir. Diğer eksik desenlerde eğrilik yalnız sınırlı sayısal kanıttır; p veya genel kapsama sertifikası yok.' if saved['outcome'].model=='PCM' else 'Eksik yanıtlı bu profilde eğrilik belirsizliği sınırlı sayısal kanıttır; GA/p veya kapsama sertifikası değildir.')
    bundle_key=(key,method,_data_fingerprint(people)if people is not None else None,tuple(identifiers)if identifiers is not None else None)
    if saved.get('masked_exports',{}).get('key')!=bundle_key:
        from reports.irt_masked_report import exports
        saved['masked_exports']=dict(key=bundle_key,**exports(report,derived,x,people,identifiers))
    if report.model in ("GRM","GPCM","NRM","PCM") or report.model in BINARY:
        cache=saved["masked_exports"]
        if cache.get("locale")!=current():
            cache["localized_zip"]=localized(cache["zip"],current())
            cache["locale"]=current()
    for ext,mime in(('docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document'),('xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'),('zip','application/zip')):
        st.download_button('Gözlenen yanıt raporu — '+ext.upper(),(saved['masked_exports'].get('localized_zip',saved['masked_exports'][ext]) if ext=='zip' else saved['masked_exports'][ext]),report.model+'_gozlenen.'+ext,mime,key='masked_export_'+ext+'_'+report.model,on_click='ignore')


def _numeric_outputs(saved,x,cols,ids,outputs,method):
    """Keep the precision result outside every legacy inference and LRT path."""
    from ui.presentation import essential
    from core.irt_python_mirt_report import LibraryReport,parameter_table
    from core.irt_python_mirt_parameters import python_mirt_binary_parameters
    from core.reproducible import public_call
    out=saved["outcome"]
    values=x.to_numpy(float)
    if out.model in BINARY:
        from core.irt_observed_binary import verified
    else:
        from core.irt_observed_polytomous import verified
    verified(out,values,cols)
    meta=dict(Model=out.model,N=len(x),Madde=len(cols),Kestirim=out.estimation,
              LogLik=out.fit.log_likelihood,Yakınsama=out.fit.converged,**out.solver_settings)
    if (saved.get('person_options') or {}).get('mask_declared'):meta['Eksiklik beyanı']=MASK_DECLARED
    params=(python_mirt_binary_parameters(out.fit,model=out.model,item_names=list(cols)) if out.model in BINARY
            else parameter_table(out.fit,out.model,list(map(str,cols)),saved["key"][4]))
    report=LibraryReport(out.model,meta,parameters=params)
    st.info(essential("Sayısal doğruluk bu veride denetlendi. Madde eğriliği aralık kapsaması göstermez. Kişi puanı belirsizliği madde kestirimlerine koşulludur."))
    if out.masked_profile.get("outside"):
        st.warning(essential("En az bir madde parametresi kütüphanenin arama sınırları dışında kestirildi. Bu sonuç yalnız sayısal inceleme içindir. Güven aralığı ve ölçek bağlama sunulmaz."))
    if outputs["summary"]:
        st.dataframe(pd.DataFrame([meta]),hide_index=True)
    if outputs["parameters"]:
        st.dataframe(params,hide_index=True)
        st.download_button("Madde parametreleri — CSV",_csv(params),"items.csv","text/csv",key="precision_items_"+out.model,on_click="ignore")
    people=None
    if outputs["persons"]:
        if not (out.model=="NRM" and method=="EAPsum"):
            try:
                people=_display_scores(saved,x,out.model,ids,method)
            except (ValueError,TypeError,KeyError) as exc:
                st.warning(essential(str(exc)))
            if people is not None:
                st.dataframe(people,hide_index=True)
                replaced_note(people)
        else:
            st.warning(essential("Nominal toplam puan bu sayısal çözümde kullanılamaz. Seçilen yöntem değiştirilmedi."))
    _masked_outputs(saved,report,x,cols,people,method,ids)
    if out.model=="2PL" and out.estimation=="ML" and values.shape in ((700,9),(500,9)) and not out.masked_profile["partial"] and not out.masked_profile.get("natural"):
        import json
        packet=public_call("core.equating_link_uncertainty","sampling_packet",out,values,list(cols))
        record_displayed(packet)
        st.download_button("ML form kovaryans paketi",json.dumps(packet,ensure_ascii=False).encode(),
                           "2PL_ML_form.json","application/json",key="sampling_packet_2PL",on_click="ignore")
