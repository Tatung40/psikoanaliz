"""Turkish G/D study screen; content-addressed results and safe exports."""
import io
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from core import generalizability as gt
from core import generalizability_advanced as ga
from core.python_mirt_dif import fingerprint
from core.generalizability_boundary import fingerprint as _legacy_fingerprint
from core.reproducible import capture_view
from ui import gtheory_runtime
from ui.presentation import essential
from ui.i18n import current as locale, export_bytes, translate
from ui.dimensionality_localfit_view import _safe, _xlsx, _zip, _png_lines


def boundary_fingerprint():
    import hashlib
    return _legacy_fingerprint() + tuple(hashlib.sha256((ga.ROOT / p).read_bytes()).hexdigest()
                                         for p in ("core/generalizability_face.py", "scripts/gtheory_reml.R"))


PAGE = 'Genellenebilirlik Kuramı (G ve D Çalışmaları)'


def exports(result, target, tables=None):
    tables = gt.report_tables(result, target) if tables is None else tables
    tables = {**tables, **{name:result[name] for name in ('diagnostics','random_effects','profile_ci') if name in result}}
    method = result["method"]
    if method.startswith(ga.METHOD):
        method = translate(ga.METHOD) + translate(method[len(ga.METHOD):])
    else:
        method = translate(method)
    report = (translate(PAGE) + translate("\nDurum: ") + result["status"] + "\n" + method +
              translate("\n\nBirey katsayıları:\n") + result['g'].to_string(na_rep="—") +
              translate("\nHata varyansları ve SEM:\n") + result['errors'].to_string(na_rep="—") +
              (translate("\nHata bütçesi (σ²/n′, sıfıra kırpılmış bileşenler):\n") + result['budget'].to_string() if 'budget' in result else '') +
              translate(f'\nHedef: {target:.3f}; D senaryoları:\n') + tables['d'].to_string(index=False))
    files = {f'{k}.csv': _safe(v).to_csv(index=True).encode('utf-8-sig') for k, v in tables.items()}
    files['G_D.xlsx'] = _xlsx(tables)
    files['RAPOR.txt'] = report.encode('utf-8')
    files['settings.json'] = json.dumps(result['settings'], ensure_ascii=False, indent=2).encode()
    files['engine.log'] = result['log'].encode()
    files['variance.png'] = _png_lines(list(range(len(result['variance']))),
        {translate('Ham varyans'): result['variance'].Variance.to_numpy(),
         translate('Katsayılarda kullanılan'): result['variance'].coefficient_variance.to_numpy()},
        translate('Varyans bileşenleri (CSV sırası)'), translate('Bileşen'), translate('Varyans'))
    files['D.png'] = _png_lines(list(range(1, len(result['d']) + 1)),
        {'Eρ²': result['d']['rho^2'], 'Φ': result['d']['phi^2']},
        translate('D çalışması'), translate('Senaryo'), translate('Katsayı'))
    if locale() == "en":
        files = {k: export_bytes(v, k, locale="en") for k, v in files.items()}
    return tables, files, report


def _levels(text):
    values = [int(s.strip()) for s in text.split(',')]
    if not values or len(values) != len(set(values)) or any(n < 1 or n > 100 for n in values):
        raise ValueError('D düzeyleri: virgülle ayrılmış, benzersiz 1–100 tamsayılar.')
    return values


@capture_view
def render(data, item_cols=()):
    st.header(PAGE)
    st.caption('Tek değişkenli: R lme4 REML · Çok değişkenli: deneysel MV-REML · Genel sertifika değildir')
    tabs = st.tabs(['Veri ve Desen', 'G Çalışması', 'Varyans Bileşenleri',
                    'D Çalışması', 'Grafikler', 'Akademik Rapor', 'Gelişmiş Çalışmalar'])
    with tabs[0]:
        st.info('Tek değişkenli G çalışmaları R lme4 REML ile kestirilir. R yoksa analiz yapılmaz; ANOVA veya ML ikame edilmez. Eski GeneralizIT kayıtları yeniden üretim için korunur.')
        gtheory_runtime.render()
        form = st.radio('Veri biçimi', ['Uzun', 'Geniş (birey × madde)', 'Çok değişkenli (uzun)'], key='gt_format', horizontal=True)
        if form=='Çok değişkenli (uzun)':
            st.session_state.pop('gt_result',None)
            from ui.generalizability_advanced_view import render as render_advanced
            render_advanced(data,multivariate_only=True)
            return
        source = data
        if form.startswith('Geniş'):
            person = st.selectbox('Birey kimliği', list(data.columns), key='gt_wide_person')
            items = st.multiselect('Madde sütunları', [c for c in data.columns if c != person],
                default=[c for c in item_cols if c in data.columns and c != person], key='gt_wide_items')
            try:
                source = gt.wide_to_long(data, person, items)
            except (ValueError, KeyError) as exc:
                st.session_state.pop('gt_result', None)
                st.error(str(exc))
                return
            design, columns, score = 'p x i', {'p': 'p', 'i': 'i'}, 'score'
        else:
            design = st.selectbox('Desen', [*gt.DESIGNS,'Yapılandırılmış desen'], key='gt_design')
            if design=='Yapılandırılmış desen':
                st.session_state.pop('gt_result',None)
                from ui.generalizability_advanced_view import _structured_design
                _structured_design(source,enabled=True)
                return
            columns = {}
            for f in gt.DESIGNS[design]:
                options = list(source.columns)
                default = options.index(f) if f in options else min(len(columns), len(options) - 1)
                columns[f] = st.selectbox({'p': 'Birey', 'i': 'Madde / görev', 'r': 'Puanlayıcı / yüzey'}[f],
                    options, index=default, key='gt_col_' + f)
            options = list(source.columns)
            score = st.selectbox('Puan', options,
                index=options.index('score') if 'score' in options else len(options) - 1, key='gt_score')
        profile = st.checkbox('REML varyansları için profil GA (isteğe bağlı; daha yavaş)',value=False,key='gt_profile')
        st.checkbox('Sabit yüzeyler (NOT VALIDATED)', value=False, disabled=True, key='gt_fixed')
        try:
            chosen = 'REML'
            prepared, counts, _ = ga.structure(source, design, columns, score)
        except (ValueError, KeyError, TypeError) as exc:
            st.session_state.pop('gt_result', None)
            st.error(str(exc))
            return
        st.dataframe(pd.DataFrame({'Yüzey': list(counts), 'Düzey (yuvalı ise ebeveyn başına)': list(counts.values())}),
                     hide_index=True)
        st.caption(f'{len(prepared)} gözlem · Seçilen kestirici: {chosen}. '+
                   ('REML: sayılar yeni dengeli D hedefidir; gözlenen dengesiz ortalamaların güvenirliği değildir.' if chosen=='REML' else
                    'Eksik/tekrarlı hücre yok; ham negatif bileşenler korunur, katsayıda kütüphane sıfırlaması uygulanır.'))
        scenarios = {'p': [counts['p']]}
        try:
            for f in counts:
                if f != 'p':
                    # Separate keys prevent carrying a crossed total into a nested per-parent count.
                    text = st.text_input(f'D çalışması {f} düzeyleri (virgülle)', str(counts[f]),
                                         key=f'gt_d_{design}_{f}')
                    scenarios[f] = _levels(text)
        except ValueError as exc:
            st.session_state.pop('gt_result', None)
            st.error(str(exc))
            return
        target = float(st.number_input('Hedef güvenirlik (Eρ² ve Φ)', 0.01, 0.99, 0.80, 0.01, key='gt_target'))
        key = fingerprint(data, (form, design, columns, score, scenarios, target, 'R-lme4-REML', chosen, profile, '0.1.2', boundary_fingerprint(),
                                 (person, tuple(items)) if form.startswith('Geniş') else ()))
        if st.session_state.get('gt_key') != key:
            st.session_state.pop('gt_result', None)
            st.session_state['gt_key'] = key
        example_run = st.session_state.pop('_example_g_run', False)
        if st.button('G ve D çalışmalarını çalıştır', type='primary', key='gt_run') or example_run:
            st.session_state.pop('gt_result', None)
            try:
                with st.spinner('G/D çalışmaları hesaplanıyor…'):
                    st.session_state['gt_result'] = ga.analyze(source, design, columns, score, scenarios, engine='REML', profile=profile)
            except (ValueError, TypeError, ArithmeticError) as exc:
                st.error(f'Analiz engellendi: {exc}')
    with tabs[6]:
        current=st.session_state.get('gt_result')
        if current is not None or st.checkbox('Örnekler / gelişmiş analizleri göster',value=False,key='gt_advanced_show'):
            from ui.generalizability_advanced_view import render as render_advanced
            render_advanced(data,current)
    result = st.session_state.get('gt_result')
    if result is None:
        return
    if result['status']=='NOT CERTIFIED':
        st.warning(essential('Modelin yakınsama veya tekillik kontrolü başarısız. G/Phi/D çıkarımları kapalı.'))
    if result["status"] == "BOUNDARY POINT / LIMITED NUMERICAL":
        st.info(essential("Sıfır varyans sınırında yalnız yerel REML nokta kestirimleri gösterilir. Bileşen SH ve GA değerleri verilmez."))
    tables = gt.report_tables(result, target)
    with tabs[1]:
        st.subheader('G çalışması — birey evreni')
        st.metric('Eρ² (göreli)', f"{result['g'].loc['p', 'rho^2']:.4f}" if not result["errors"].empty else "—")
        st.metric('Φ (mutlak)', f"{result['g'].loc['p', 'phi^2']:.4f}" if not result["errors"].empty else "—")
        st.dataframe(result['anova'])
        st.caption(result['method'])
        st.dataframe(result['errors'])
        if 'budget' in result:
            e = result['errors'].iloc[0]
            st.caption(f"Göreli SEM = √σ²(δ) = {e.relative_sem:.4g}; mutlak SEM = √σ²(Δ) = {e.absolute_sem:.4g} (puan birimi). "
                       'Göreli hata yalnız birey içeren etkileşimlerden, mutlak hata buna ek olarak yüzey ana etkilerinden oluşur.')
            st.dataframe(result['budget'])
            st.caption('Hata bütçesi: her bileşenin σ²/n′ katkısı; sütun toplamları hata varyanslarına eşittir.')
    with tabs[2]:
        st.dataframe(result['variance'])
        if (result['variance'].Variance < 0).any():
            st.warning('Negatif bileşenler var. Ham değerler tabloda korunur; katsayılarda sıfıra kırpılır. '
                       'Bu sınır durumu yorumu ve D kestirimlerini sınırlar.')
    with tabs[3]:
        d = tables['d']
        st.dataframe(d, hide_index=True)
        candidates = d[d.target_met].sort_values('measurement_units_per_person')
        if not candidates.empty:
            st.success('Girilen senaryolar içinde hedefe en az ölçme birimiyle ulaşan: ' +
                       ', '.join(f'{f}={int(candidates.iloc[0][f])}' for f in counts if f != 'p'))
        else:
            st.info('Girilen senaryolarda her iki hedefi karşılayan tasarım yok.')
        st.caption('En az birim yalnız girilen adaylar arasındadır; evrensel optimizasyon veya maliyet eşitliği değildir.')
    with tabs[4]:
        st.plotly_chart(px.bar(result['variance'].reset_index(names='source'), x='source', y='Variance',
                               title='Ham varyans bileşenleri'), use_container_width=True)
        st.plotly_chart(px.line(d.reset_index(names='scenario'), x='scenario', y=['rho^2', 'phi^2'],
                                markers=True, title='D çalışması katsayıları'), use_container_width=True)
        other = [f for f in counts if f != 'p']
        if len(other) == 2 and all(d[f].nunique() > 1 for f in other):
            st.plotly_chart(px.density_heatmap(d, x=other[0], y=other[1], z='phi^2', histfunc='avg',
                                              title='D çalışması Φ'), use_container_width=True)
    with tabs[5]:
        _, files, report = exports(result, target, tables)
        st.text(report)
        st.download_button('XLSX indir', files['G_D.xlsx'], 'G_D.xlsx', key='gt_xlsx', on_click='ignore')
        st.download_button('ZIP (CSV/XLSX/PNG/rapor)', _zip(files), 'G_D.zip', key='gt_zip', on_click='ignore')
        st.download_button('Varyans CSV indir', files['variance.csv'], 'variance.csv', key='gt_csv', on_click='ignore')
        st.download_button('Grafik PNG indir', files['variance.png'], 'variance.png', key='gt_png', on_click='ignore')
        st.caption('Çalıştırılan veri ve ayarları taşıyan .py/ZIP: ortak </> Python Kodları sekmesinde.')
