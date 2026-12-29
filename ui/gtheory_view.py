"""Generalizability Theory page: data, design, estimation, G study, D study, figures and reports."""
import json

import numpy as np
import pandas as pd
import streamlit as st

from core import gtheory as G
from core.python_mirt_dif import fingerprint
from core.reproducible import capture_view, displayed
from reports import gtheory_outputs as O
from ui import gtheory_runtime
from ui.academic_word import CTX
from ui.dimensionality_localfit_view import _safe, _xlsx, _zip
from ui.i18n import current as locale, export_bytes, matplotlib_text, translate
from ui.presentation import essential

PAGE = 'Genellenebilirlik Kuramı (G ve D Çalışmaları)'
LONG, WIDE, MULTI = 'Uzun', 'Geniş (birey × madde)', 'Çok değişkenli (uzun)'
CUSTOM = 'custom'
DESIGN_NAMES = {
    'p x i': 'p × i — bireyler maddelerle çaprazlanmış',
    'p x r': 'p × r — bireyler puanlayıcılarla çaprazlanmış',
    'i:p': 'i:p — her birey farklı maddeleri yanıtlıyor',
    'p x i x r': 'p × i × r — bütün yüzeyler çaprazlanmış',
    'p x (r:i)': 'p × (r:i) — puanlayıcılar maddelerin içinde',
    'p x (i:r)': 'p × (i:r) — maddeler puanlayıcıların içinde',
    '(r:p) x i': '(r:p) × i — her bireyin kendi puanlayıcıları var',
    '(i:p) x r': '(i:p) × r — her bireyin kendi maddeleri var',
    'r:(p x i)': 'r:(p × i) — her birey ve madde için ayrı puanlayıcılar',
    'r:i:p': 'r:i:p — puanlayıcı maddede, madde bireyde yuvalanmış',
    'i:r:p': 'i:r:p — madde puanlayıcıda, puanlayıcı bireyde yuvalanmış',
    '(p:i) x r': '(p:i) × r — bireyler maddelerin (veya grupların) içinde',
    '(p:r) x i': '(p:r) × i — bireyler puanlayıcıların (veya sınıfların) içinde',
    'p:i:r': 'p:i:r — birey maddede, madde puanlayıcıda yuvalanmış (tekrarlı)',
    'p:r:i': 'p:r:i — birey puanlayıcıda, puanlayıcı maddede yuvalanmış (tekrarlı)',
    'p:(i x r)': 'p:(i × r) — bireyler madde ve puanlayıcı hücrelerinde (tekrarlı)',
    'p x i x r x o': 'p × i × r × o — bütün yüzeyler çaprazlanmış',
    'p x (r:i) x o': 'p × (r:i) × o — puanlayıcılar maddelerin içinde',
    'p x (i:r) x o': 'p × (i:r) × o — maddeler puanlayıcıların içinde',
    'p x (r:(i x o))': 'p × (r:(i × o)) — her madde ve zaman için ayrı puanlayıcılar',
    'p x (r:i:o)': 'p × (r:i:o) — puanlayıcı maddede, madde zamanda yuvalanmış',
    CUSTOM: 'Kendi desenimi tanımla',
}
ESTIMATORS = {G.ANOVA: 'ANOVA (beklenen kareler ortalaması)', G.REML: 'REML (kısıtlı en çok olabilirlik)'}
MOMENTS = {G.HENDERSON1: 'Henderson I', G.HENDERSON3: 'Henderson III (ardışık)'}
SCOPES = {'within': 'Aynı katmandaki bireyler', 'across': 'Bütün bireyler (katman, bireyin özelliği sayılır)'}
TRANSLATED_CHOICES = ('gt_design', 'gt_fixed', 'gt_custom_facets', 'gt_estimators', 'gt_axis', 'gt_csv_table', 'gt_png_name',
                      'gt_mv_design_', 'gt_mv_independent')
REFERENCES = (
    'Brennan, R. L. (2001). *Generalizability theory*. Springer.',
    'Cronbach, L. J., Gleser, G. C., Nanda, H. ve Rajaratnam, N. (1972). *The dependability of behavioral measurements*. Wiley.',
    'Shavelson, R. J. ve Webb, N. M. (1991). *Generalizability theory: A primer*. Sage.',
    'Searle, S. R., Casella, G. ve McCulloch, C. E. (1992). *Variance components*. Wiley.')
HINTS = {'p': ('p', 'person', 'birey', 'ogrenci', 'student'), 'i': ('i', 'item', 'madde', 'task', 'gorev'),
         'r': ('r', 'rater', 'puanlayici', 'judge'), 'o': ('o', 'occasion', 'zaman', 'time'), 't': ('t',),
         'score': ('score', 'puan', 'y'), 'dimension': ('dimension', 'boyut', 'dim', 'subtest')}


# ------------------------------------------------------------------ small display helpers
def _table(title, frame, **config):
    """One titled panel per table; the title also names the table in the Word report."""
    frame = frame.copy()
    frame.attrs['title'] = title
    settings = {}
    for column in frame.columns:
        if pd.api.types.is_float_dtype(frame[column]):
            settings[column] = st.column_config.NumberColumn(format=f'%.{2 if column == O.COST else 4}f')
        elif column != frame.columns[0] and column in config.get('numeric', frame.columns) and not pd.api.types.is_numeric_dtype(frame[column]):
            settings[column] = st.column_config.TextColumn(alignment='right')
    with st.expander(title):
        st.dataframe(frame, hide_index=True, column_config=settings or None)


def _figure(title, fig):
    import matplotlib.pyplot as plt
    fig.set_label(title)
    with st.expander(title):
        st.pyplot(fig)
    plt.close(fig)


def _png(fig):
    import io
    import matplotlib.pyplot as plt
    out = io.BytesIO()
    with matplotlib_text(fig):
        fig.savefig(out, format='png', dpi=200, facecolor='white')
    plt.close(fig)
    return out.getvalue()


def _cells(count, width=3):
    """Cells filled row by row, so that they keep their order when a phone stacks them."""
    return [cell for _ in range(0, count, width) for cell in st.columns(width)]


def _file(name):
    """Portable file name of a table or figure."""
    return name.translate(str.maketrans('çğıöşüÇĞİÖŞÜ :,', 'cgiosuCGIOSU___'))


def _say(text):
    st.markdown(essential(text))


def _note(text, result=False, warning=False):
    """A statement about this analysis: shown here and carried into the Word report."""
    page = CTX.get()
    if page is not None:
        page.setdefault('gt_notes', []).append(text)
    if warning:
        st.warning(essential(text))
    else:
        st.markdown('- ' + text if result else essential(text))


def _word(slot, method):
    """Word report of exactly the tables and figures rendered on this page."""
    page = CTX.get()
    if page is None:
        return
    tables, figures = page['gt_start']
    payload = O.word_report(method, page.get('gt_notes', []), page['tables'][tables:], page['figures'][figures:], REFERENCES)
    slot.download_button('Word raporu', payload, 'genellenebilirlik.docx', key='academic_word', on_click='ignore',
                         mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document')


def _localized(files):
    """Bundle members in the language of the page; data, code and settings stay as they are."""
    return {_file(translate(k)) + e: export_bytes(v, k + e) for (k, e), v in files.items()}


def _choose(label, options, role, key, taken=()):
    options = list(options)
    lower = {str(c).casefold(): c for c in reversed(options)}
    default = next((lower[h] for h in HINTS[role] if h in lower and lower[h] not in taken), None)
    if default is None:
        default = next((c for c in options if c not in taken), options[0])
    return st.selectbox(label, options, index=options.index(default), key=key)


def _relabel():
    """Streamlit keeps the labels displayed before a language change as the selection.
    Setting the selected values again shows them in the new language."""
    state, language = st.session_state, locale()
    if state.get('_gt_language', language) != language:
        for key in [k for k in state if str(k).startswith(TRANSLATED_CHOICES)]:
            state[key] = state[key]
    state['_gt_language'] = language


def _several(label, names, key, default=(), **options):
    st.session_state.setdefault(key, list(default))
    return st.multiselect(label, list(names), format_func=names.__getitem__, key=key, **options)


def _facet_names(facets):
    return {f: f'{f} — {O.FACETS[f]}' for f in facets if f != 'p'}


def _levels(text):
    try:
        values = sorted({int(v) for v in text.replace(';', ',').split(',') if v.strip()})
    except ValueError:
        values = []
    if not values or values[0] < 1 or values[-1] > 10_000:
        raise G.GTheoryError('Düzey sayılarını virgülle ayrılmış pozitif tam sayılar olarak yazın (örneğin 2, 4, 6).')
    return values


def _default_levels(n):
    return ', '.join(str(v) for v in sorted({max(1, n // 2), n, n + max(1, n // 2), 2 * n, 3 * n}))


def _reset(key, name='gt_result'):
    if st.session_state.get(name + '_key') != key:
        st.session_state.pop(name, None)
        st.session_state[name + '_key'] = key


# ------------------------------------------------------------------ steps 1-4
def _wide(data, item_cols):
    person = _choose('Birey kimliği', data.columns, 'p', 'gt_wide_person')
    items = st.multiselect('Madde sütunları', [c for c in data.columns if c != person], key='gt_wide_items',
                           default=[c for c in item_cols if c in data.columns and c != person])
    if len(items) < 2:
        raise G.GTheoryError('En az iki madde sütunu seçin.')
    return pd.DataFrame({'p': np.repeat(data[person].to_numpy(), len(items)), 'i': np.tile([str(c) for c in items], len(data)),
                         'score': data[items].to_numpy(dtype=object).ravel()})


def _custom():
    facets = ['p', *_several('Yüzeyler', _facet_names('irot'), 'gt_custom_facets', ['i', 'r'])]
    if len(facets) < 2:
        raise G.GTheoryError('Birey dışında en az bir yüzey seçin.')
    parents, slots = {}, st.columns(len(facets))
    for f, slot in zip(facets, slots):
        chosen = slot.multiselect(f'{f} hangi yüzeyin içinde?', [g for g in facets if g != f], key='gt_custom_parent_' + f, placeholder='Hiçbiri')
        if chosen:
            parents[f] = chosen
    return dict(facets=facets, parents=parents, replicated=False)


def _design_step(wide):
    if wide:
        design = 'p x i'
        _say('Geniş veri **p × i** desenini oluşturur: her satır bir birey, her sütun bir madde.')
    else:
        design = st.selectbox('Ölçme deseni', list(DESIGN_NAMES), format_func=DESIGN_NAMES.__getitem__, key='gt_design')
    spec = _custom() if design == CUSTOM else design
    needs = not isinstance(spec, dict) and G.DESIGNS[spec]['replicated']
    replicated = needs or (not wide and st.checkbox('Hücrelerde birden çok gözlem var (tekrar ölçümü)', key='gt_replicated'))
    return design, spec, bool(replicated)


def _facet_step(source, plan, wide):
    facets = plan['facets']
    if wide:
        columns, score = {'p': 'p', 'i': 'i'}, 'score'
    else:
        columns, slots = {}, _cells(len(facets) + 1)
        for n, f in enumerate(facets):
            with slots[n]:
                columns[f] = _choose(f'{f} — {O.FACETS[f]}', source.columns, f, 'gt_col_' + f, tuple(columns.values()))
        with slots[len(facets)]:
            score = _choose('Puan', source.columns, 'score', 'gt_score', tuple(columns.values()))
    fixed = _several('Sabit yüzeyler (sonuçlar yalnız bu düzeylere genellenir)', _facet_names(facets), 'gt_fixed', placeholder='Yüzey seçin')
    scope = 'within'
    if plan['strata']:
        scope = st.radio('Karşılaştırılan bireyler', list(SCOPES), format_func=SCOPES.__getitem__, key='gt_scope', horizontal=True)
    return columns, score, tuple(fixed), scope


def _estimation_step():
    estimators = _several('Varyans bileşeni kestiricileri', ESTIMATORS, 'gt_estimators', ESTIMATORS, placeholder='Kestirici seçin')
    left, right = st.columns([1, 2])
    moment = right.radio('Dengesiz veride ANOVA yöntemi', list(MOMENTS), format_func=MOMENTS.__getitem__, key='gt_moment', horizontal=True)
    level = left.selectbox('Güven düzeyi (%)', [.90, .95, .99], index=1, format_func=lambda v: f'{100 * v:g}', key='gt_level')
    profile = G.REML in estimators and right.checkbox('Ayrı ML profil aralıkları (daha yavaş)', key='gt_profile')
    return tuple(estimators), moment, float(level), bool(profile)


# ------------------------------------------------------------------ results
def _notes(result):
    plan = result['plan']
    if result['missing']:
        _note(f'Puanı eksik {result["missing"]} satır çözümleme dışında bırakıldı; bu hücreler boş kabul edildi.')
    if not result['balanced']:
        sizes = ', '.join(f'{f} {n}' for f, n in result['sizes'].items())
        _note(f'Veri dengesiz. Katsayılar, birey başına şu düzey sayılarına sahip dengeli bir desen için hesaplandı: {sizes}.')
    for note in result['notes']:
        _note(f'{note["facet"]} etiketleri farklı {", ".join(note["parents"])} düzeylerinde yineleniyor; '
             'seçilen desene göre bunlar farklı düzeyler sayıldı.')
    for name, reason in result['refused'].items():
        _note(f'{name}: {reason}', warning=True)
    if plan['fixed']:
        _note(f'Sabit yüzey: {", ".join(plan["fixed"])}. Sonuçlar yalnız çözümlenen düzeylere genellenir.')


def _g_study(result, columns):
    _table('Veri yapısı', O.structure_table(result, columns), numeric=('Düzey sayısı', 'Birey başına düzey'))
    a = result['estimates'].get(G.ANOVA)
    if a:
        _table('ANOVA Tablosu', O.anova_table(a), numeric=('Kareler toplamı', O.DF, 'Kareler ortalaması'))
        ems = a['ems'].rename(columns=result['plan']['labels'], index=result['plan']['labels'])
        _table('Beklenen Kareler Ortalamaları', ems.add_prefix('σ²(').rename(columns=lambda c: c + ')').rename_axis(O.SOURCE).reset_index())
        if a['method'] == G.HENDERSON1:
            _note('Henderson I kareler toplamları hücre toplamlarından hesaplanır; dengesiz veride negatif olabilir ve F testi oluşturmaz.')
        elif a['method'] == G.HENDERSON3:
            _note('Henderson III kareler toplamları ardışıktır: her etki, tabloda kendinden önce gelen etkilerden arındırılmıştır.')
    r = result['estimates'].get(G.REML)
    if r and not a:
        _say('REML kareler toplamı üretmez. ANOVA tablosu için kestirici olarak ANOVA da seçilmelidir.')


def _components(result):
    for name, estimate in result['estimates'].items():
        title = 'ANOVA varyans bileşenleri' if name == G.ANOVA else 'REML varyans bileşenleri'
        _table(title, O.component_table(estimate, result['level'], name),
               numeric=('Varyans kestirimi', 'Katsayılarda kullanılan', 'Toplam varyans (%)', 'Standart hata', f'%{100 * result["level"]:g} güven aralığı', 'Yaklaşık sd'))
        table = estimate['table']
        negative = [s for s, v in zip(table.source, table.raw) if v < 0]
        if negative:
            _note(f'Negatif ANOVA kestirimi: {", ".join(negative)}. Ham değer korunur; katsayılarda 0 kullanılır.')
        if name == G.REML and estimate['diagnostics']['boundary']:
            _note(f'REML sınır çözümü: {", ".join(estimate["diagnostics"]["boundary"])} bileşeni 0 olarak kestirildi.')
            _say('Sıfır sınırındaki bileşenler için standart hata verilmez.')
            if 'se' in table:
                _note('Pozitif bileşenlerin standart hataları, sıfır bileşenler sabit tutularak hesaplanır. Sınırda güven aralığı verilmez.')
    a = result['estimates'].get(G.ANOVA)
    if a is not None and 'se' in a['table']:
        if 'exact' in set(a['table'].get('interval', [])):
            _say('ANOVA aralıkları: artık varyans için tam χ², diğer bileşenler için Satterthwaite yaklaşımı.')
        elif 'lower' in a['table']:
            _say('ANOVA aralıkları: bütün bileşenler için Satterthwaite yaklaşımı.')
        _say('Standart hatalar ve aralıklar normal dağılım varsayar; düzey sayısı azken kapsama oranları nominal düzeyden sapabilir.')
    r = result['estimates'].get(G.REML)
    if r and r['diagnostics']['profile_requested'] is not None:
        _note(O.PROFILE_MESSAGES[r['diagnostics']['profile_status']])
        if r['ml_profile'] is not None:
            _table('ML profil aralıkları', O.profile_table(r))
    _table('Kestirim tanılaması', O.diagnostics_table(result), numeric=())


def _coefficients(result, estimator, role, target):
    table = O.coefficient_table(result)
    if table is None:
        _note(result['plan'].get('coefficient_reason') or next(iter(result['estimates'].values()))['reason'])
        return False
    estimate = result['estimates'][estimator]
    if estimate['coefficients']:
        c = estimate['coefficients']
        for slot, (label, value) in zip(st.columns(4), (('Eρ²', f'{c["g"]:.3f}'), ('Φ', f'{c["phi"]:.3f}'),
                                                        ('Bağıl SEM', O.number(c['relative_sem'], 3)), ('Mutlak SEM', O.number(c['absolute_sem'], 3)))):
            slot.metric(f'{label} · {estimator}', value)
    _table('G Çalışması Sonuçları', table)
    if not estimate['coefficients']:
        _note(estimate['reason'])
    if role:
        _table(f'Evren Puanı Varyansı ve Hata Varyansları ({estimator})', O.budget_table(result, estimator, role),
               numeric=('Bölen', 'Ortalama puana katkı', 'Bağıl hatadaki pay (%)', 'Mutlak hatadaki pay (%)'))
        for line in O.interpretation(result, estimator, target, role):
            _note(line, result=True)
    return bool(estimate['coefficients'])


def _cut_scores(result, estimator):
    text = st.text_input('Kesme puanları (isteğe bağlı, virgülle ayırın)', key='gt_cuts')
    if not text.strip():
        return None
    try:
        cuts = [float(v.replace(',', '.')) for v in text.replace(';', ' ').replace(', ', ' ').split()] if ' ' in text.strip() else \
            [float(v) for v in text.split(',')]
        frame = G.phi_lambda(result, estimator, cuts)
    except ValueError as exc:
        st.warning(essential(str(exc) if isinstance(exc, G.GTheoryError) else 'Kesme puanlarını sayı olarak yazın.'))
        return None
    if frame.phi_lambda.isna().any():
        _note('Düzeltilmiş pay pozitif olmayan kesme puanlarında Φ(λ) tanımsızdır.')
    _table(f'Kesme puanına göre güvenirlik Φ(λ) ({estimator})', pd.DataFrame({
        'Kesme puanı (λ)': O._column(frame.cut), 'Ortalama': O._column(frame['mean']), 'Φ(λ)': O._column(frame.phi_lambda, 4)}))
    return frame


def _decision(result, estimator, design, target):
    plan, sizes = result['plan'], result['sizes']
    free = G._decision_facets(plan)
    if not free:
        _say('Bütün yüzeyler sabit olduğundan değiştirilebilecek bir düzey sayısı yoktur.')
        return {}, None
    scenarios, slots = {}, _cells(len(free), min(len(free), 3))
    for n, f in enumerate(free):
        text = slots[n].text_input(f'{f} — {O.FACETS[f]}: denenecek düzey sayıları', _default_levels(sizes[f]), key=f'gt_d_{design}_{f}')
        scenarios[f] = _levels(text)
    frame = G.d_study(result, estimator, scenarios)
    shown = O.decision_table(frame, free)
    if len(shown) > 500:
        _say(f'Tabloda ilk 500 senaryo gösteriliyor; {len(shown)} senaryonun tamamı Excel ve CSV dosyalarındadır.')
    _table(f'Karar Çalışması Sonuçları ({estimator})', shown.head(500))
    criterion = st.radio('Hedefin uygulanacağı katsayı', ['g', 'phi'], format_func={'g': 'Eρ²', 'phi': 'Φ'}.__getitem__, horizontal=True, key='gt_criterion')
    needed = G.required_sizes(result, estimator, target, criterion)
    _table(f'Hedef güvenirlik için gerekli düzey sayısı ({estimator})', O.required_table(needed, criterion),
           numeric=[c for c in O.required_table(needed, criterion).columns[1:]])
    _say('Her satırda tek yüzey değiştirilir. Arama 1000 düzeyle sınırlıdır.')
    persons = int(result['counts'].set_index('facet').levels['p'])
    with st.container(border=True):
        st.markdown('**Güvenirlik ve Maliyet Senaryoları**')
        cells = st.columns(3)
        people = cells[0].number_input('Birey sayısı', 1, 1_000_000, persons, key='gt_cost_persons')
        each = cells[1].number_input('Gözlem başına maliyet', 0., value=1., key='gt_cost_observation')
        budget = cells[2].number_input('Toplam bütçe (0: sınır yok)', 0., value=0., key='gt_cost_budget')
        priced, costs = [f for f in free if f != 'rep'], {}
        for slot, f in zip(st.columns(max(len(priced), 1)), priced):
            costs[f] = slot.number_input(f'{f} — {O.FACETS[f]}: düzey başına maliyet', 0., value=0., key='gt_cost_' + f)
        best = G.optimize(result, estimator, scenarios, target, criterion, budget or None, int(people), each, costs)
        _say('Arama yalnız yukarıda yazılan düzey sayılarının bütün birleşimlerini kapsar. Yuvalanmış yüzeylerde her üst düzey için ayrı düzeyler sayılır.')
        brief = O.RATIOS
        if len(best['minimal']):
            _table(f'Hedefi karşılayan en küçük desenler ({estimator})', O.decision_table(best['minimal'], free, brief).head(100))
            if len(best['minimal']) > 1:
                _table(f'Hedefi karşılayan en düşük maliyetli desen ({estimator})', O.decision_table(best['cheapest'], free, brief))
        else:
            _say(f'Denenen {len(frame)} senaryonun hiçbiri {target:.2f} hedefini karşılamıyor.')
        if best['within_budget'] is not None:
            if len(best['within_budget']):
                _table(f'Bütçe içindeki en güvenilir desen ({estimator})', O.decision_table(best['within_budget'], free, brief))
            else:
                _say(f'Denenen {len(frame)} senaryonun hiçbiri bütçeye sığmıyor.')
    tables = {'D çalışması': frame, 'Maliyet': best['candidates'], 'En küçük desenler': best['minimal'].reset_index(drop=True)}
    tables['Gerekli düzeyler'] = needed.rename(columns={'facet':'Yüzey','current':'Mevcut düzey','required':'Gerekli en az düzey',
                                                        'coefficient':'Eρ²' if criterion=='g' else 'Φ','largest':'1000 düzeyde katsayı'})
    tables['En düşük maliyet'] = best['cheapest'].reset_index(drop=True)
    if best['within_budget'] is not None:
        tables['Bütçe içindeki en iyi desen'] = best['within_budget'].reset_index(drop=True)
    return tables, dict(frame=frame, free=free, scenarios=scenarios,
                        search=dict(target=target, criterion=criterion, persons=people, observation_cost=each,
                                    level_costs=costs, budget=budget or None))


def _figures(result, decision, target):
    figures = {}
    _figure('Varyans bileşenlerinin payı', O.variance_figure(result))
    figures['Varyans bileşenleri'] = lambda: O.variance_figure(result)
    if decision:
        frame, free = decision['frame'], decision['free']
        moving = [f for f in free if frame[f].nunique() > 1]
        if moving:
            x = st.selectbox('Yatay eksendeki yüzey', moving, format_func=lambda f: f'{f} — {O.FACETS[f]}', key='gt_axis') if len(moving) > 1 else moving[0]
            by = next((f for f in moving if f != x), None)
            part = frame
            for f in moving:
                if f not in (x, by):
                    levels = frame[f].unique()
                    keep = result['sizes'][f] if result['sizes'][f] in levels else levels[0]
                    part = part[part[f] == keep]
                    _say(f'Grafiklerde {f} düzey sayısı {keep} olarak sabit tutuldu.')
            _figure('Güvenirlik katsayıları ve düzey sayısı', O.coefficient_figure(part, x, by, target))
            _figure('Ölçmenin standart hatası ve düzey sayısı', O.sem_figure(part, x, by))
            figures['Güvenirlik katsayıları'] = lambda: O.coefficient_figure(part, x, by, target)
            figures['Ölçmenin standart hataları'] = lambda: O.sem_figure(part, x, by)
    figures['Ölçme deseni'] = lambda: O.design_figure(result['plan'])
    return figures


def _reports(result, source, columns, score, tables, figures, scenarios, estimator, search=None):
    english = locale() == 'en'
    base, code = ('generalizability', 'analysis.R') if english else ('genellenebilirlik', 'cozumleme.R')
    counts = result['counts'].set_index('facet')
    method = [f'Ölçme deseni: {result["plan"]["name"].replace(" x ", " × ")}', f'Birey sayısı: {int(counts.levels["p"])}',
              f'Gözlem sayısı: {result["observations"]}',
              'Yüzeyler: ' + ', '.join(f'{f} {int(r.levels)}' + (' (sabit)' if r.fixed else '') for f, r in counts.iterrows() if f != 'p')]
    method += [f'Varyans bileşeni kestirimi: {O.METHODS[e.get("method", name)]}' for name, e in result['estimates'].items()]
    method += [f'Karar çalışması bileşenleri: {estimator}', f'Güven düzeyi: {100 * result["level"]:g} / 100']
    script = O.r_script(result, source, columns, score, scenarios, locale())
    pictures = {name: _png(build()) for name, build in figures.items()}
    workbook = _xlsx(tables)
    csv = {name: _safe(frame).to_csv(index=False).encode('utf-8-sig') for name, frame in tables.items()}
    diag = result['estimates'].get(G.REML, {}).get('diagnostics', {})
    settings = dict(result['settings'], profile_status=diag.get('profile_status'), profile_level=diag.get('profile_level'),
                    search=search, refused=result['refused'], scope=result['scope'], level=result['level'], sizes=result['sizes'], scenarios=scenarios,
                    decision_estimator=estimator, versions=result['estimates'].get(G.REML, {}).get('diagnostics', {}).get('versions'))
    bundle = {**_localized({(k, '.csv'): v for k, v in csv.items()} | {(k, '.png'): v for k, v in pictures.items()}),
              base + '.xlsx': export_bytes(workbook, base + '.xlsx'), code: script.encode('utf-8'),
              'data.csv': O.analysis_data(source, columns, score).to_csv(index=False).encode('utf-8'),
              'settings.json': json.dumps(settings, ensure_ascii=False, indent=2, default=str).encode('utf-8')}
    slots = _cells(4, 2)
    _word(slots[0], method)
    slots[1].download_button('Excel (bütün tablolar)', workbook, base + '.xlsx', key='gt_xlsx', on_click='ignore')
    slots[2].download_button('ZIP (tablolar, grafikler, veri, R kodu)', _zip(bundle), base + '.zip', key='gt_zip', on_click='ignore')
    slots[3].download_button('R çözümleme kodu', script, code, 'text/x-r-source', key='gt_r', on_click='ignore')
    left, right = st.columns(2)
    chosen = left.selectbox('CSV tablosu', list(csv), key='gt_csv_table')
    left.download_button('Tabloyu CSV olarak indir', csv[chosen], _file(translate(chosen)) + '.csv', 'text/csv', key='gt_csv', on_click='ignore')
    picture = right.selectbox('Grafik', list(pictures), key='gt_png_name')
    right.download_button('Grafiği PNG olarak indir', pictures[picture], _file(translate(picture)) + '.png', 'image/png', key='gt_png', on_click='ignore')
    _references(REFERENCES)


def _references(entries):
    st.markdown('**Kaynaklar**')
    for reference in entries:
        _say('- ' + reference)


def _show(result, source, columns, score, design):
    displayed(result)
    st.divider()
    _notes(result)
    names = list(result['estimates'])
    top = st.columns([2, 1])
    default = G.REML if not result['balanced'] and G.REML in names else names[0]
    estimator = top[0].radio('Katsayılar ve karar çalışması için kullanılacak bileşenler', names, index=names.index(default),
                             format_func=ESTIMATORS.__getitem__, horizontal=True, key='gt_estimator')
    target = float(top[1].number_input('Hedef güvenirlik', .01, .99, .80, .01, key='gt_target'))
    role = None if result['plan'].get('coefficient_reason') else G._error_structure(result['plan'], result['scope'])
    tabs = st.tabs(['5. G çalışması ve ANOVA', '6. Varyans bileşenleri', '7. Hatalar ve katsayılar', '8. D çalışması', '9. Grafikler', '10. Raporlar'])
    decisions, decision = {}, None
    with tabs[0]:
        _g_study(result, columns)
    with tabs[1]:
        _components(result)
    with tabs[2]:
        ready = _coefficients(result, estimator, role, target)
        if ready:
            cut = _cut_scores(result, estimator)
            if cut is not None:
                decisions['Kesme puanı'] = cut.rename(columns={'cut': 'Kesme puanı (λ)', 'mean': 'Ortalama', 'phi_lambda': 'Φ(λ)'})
    with tabs[3]:
        if ready:
            try:
                extra, decision = _decision(result, estimator, design, target)
                decisions.update(extra)
            except G.GTheoryError as exc:
                st.warning(essential(str(exc)))
        else:
            _say('Güvenirlik katsayıları tanımlı olmadığından karar çalışması yapılamaz.')
    with tabs[4]:
        figures = _figures(result, decision, target)
    with tabs[5]:
        scenarios = decision['scenarios'] if decision else {f: [result['sizes'][f]] for f in G._decision_facets(result['plan'])}
        _reports(result, source, columns, score, O.full_tables(result, columns, decisions), figures, scenarios, estimator, decision and decision['search'])


# ------------------------------------------------------------------ multivariate
MV_ANOVA, MV_REML = 'mv_anova', 'mv_reml'
MV_NAMES = {MV_ANOVA: 'ANOVA (beklenen çarpım ortalamaları, dengeli veri)', MV_REML: 'REML (yalnız kovaryans matrisleri, p × i, eksik hücreye izin verir)'}


def _matrix(frame, decimals=None):
    d = O._decimals(frame.to_numpy(float).ravel()) if decimals is None else decimals
    return frame.apply(lambda c: O._column(c, d)).rename_axis('Boyut').reset_index()


def _multivariate(data, run=False):
    with st.container(border=True):
        st.markdown('#### 2. Desen seçimi')
        method = st.radio('Kestirim yöntemi', list(MV_NAMES), format_func=MV_NAMES.__getitem__, key='gt_mv_estimator')
        options = ['p x i'] if method == MV_REML else [k for k, v in G.DESIGNS.items() if 'p' not in v['parents'] and not v['replicated']]
        design = st.selectbox('Her boyuttaki ölçme deseni', options, format_func=DESIGN_NAMES.__getitem__, key='gt_mv_design_' + method)
    facets = G.DESIGNS[design]['facets']
    with st.container(border=True):
        st.markdown('#### 3. Yüzeylerin tanımlanması')
        columns, slots = {}, _cells(len(facets) + 2)
        for n, f in enumerate(facets):
            with slots[n]:
                columns[f] = _choose(f'{f} — {O.FACETS[f]}', data.columns, f, 'gt_mv_col_' + f, tuple(columns.values()))
        with slots[len(facets)]:
            dimension = _choose('Boyut (alt test)', data.columns, 'dimension', 'gt_mv_dimension', tuple(columns.values()))
        with slots[len(facets) + 1]:
            score = _choose('Puan', data.columns, 'score', 'gt_mv_score', (*columns.values(), dimension))
        independent = () if method == MV_REML else tuple(_several(
            'Her boyutta farklı düzeyleri olan yüzeyler', _facet_names(facets), 'gt_mv_independent', placeholder='Yüzey seçin'))
        names = [str(v) for v in pd.unique(data[dimension].dropna())][:10]
        weights = {}
        if method == MV_ANOVA and 2 <= len(names):
            st.markdown('Bileşik puan ağırlıkları')
            for slot, name in zip(st.columns(len(names)), names):
                weights[name] = slot.number_input(name, value=1 / len(names), key='gt_mv_w_' + name, format='%.4f')
    _reset(fingerprint(data, (method, design, columns, dimension, score, independent, weights)), 'gt_mv_result')
    if st.button('Çok değişkenli G çalışmasını çalıştır', type='primary', key='gt_mv_run') or run:
        st.session_state.pop('gt_mv_result', None)
        try:
            with st.spinner('Varyans ve kovaryans bileşenleri kestiriliyor…'):
                if method == MV_ANOVA:
                    st.session_state['gt_mv_result'] = {'moments': G.multivariate(data, design, columns, score, dimension, independent, weights)}
                else:
                    from core import multivariate_reml
                    st.session_state['gt_mv_result'] = {'raw': multivariate_reml.multivariate(data, columns['p'], columns['i'], dimension, score)}
        except (ValueError, TypeError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
            st.error(str(exc))
    result = st.session_state.get('gt_mv_result')
    if not result:
        return
    if 'raw' in result:
        _covariances_only(result['raw'])
    else:
        _multivariate_results(result['moments'], data, columns, score, dimension)


def _covariances_only(raw):
    displayed(raw)
    st.divider()
    names = {'universe': 'Evren puanı kovaryans matrisi', 'facet': 'Yüzey kovaryans matrisi', 'residual': 'Artık kovaryans matrisi'}
    tables = {k: pd.DataFrame(m, index=raw['dimensions'], columns=raw['dimensions']) for k, m in raw['matrices'].items()}
    for k, frame in tables.items():
        _table(names.get(k, k), _matrix(frame))
    _note('Bu yöntem deneyseldir: eksik hücreli veride yalnız kovaryans matrisleri verilir; katsayı ve güven aralığı sunulmaz.')
    settings = {**raw['settings'], 'dimensions': raw['dimensions'], 'diagnostics': raw['diagnostics']}
    _mv_downloads({names.get(k, k): v.rename_axis('Boyut').reset_index() for k, v in tables.items()}, settings,
                  ['Ölçme deseni: p × i', 'Kestirim: REML', f'Boyut sayısı: {len(raw["dimensions"])}'])


def _mv_downloads(tables, settings, method):
    base = 'multivariate_generalizability' if locale() == 'en' else 'cok_degiskenli_genellenebilirlik'
    workbook = _xlsx(tables)
    bundle = {**_localized({(k, '.csv'): _safe(v).to_csv(index=False).encode('utf-8-sig') for k, v in tables.items()}),
              base + '.xlsx': export_bytes(workbook, base + '.xlsx'),
              'settings.json': json.dumps(settings, ensure_ascii=False, indent=2, default=str).encode()}
    slots = st.columns(3)
    _word(slots[0], method)
    slots[1].download_button('Excel (bütün tablolar)', workbook, base + '.xlsx', key='gt_mv_xlsx', on_click='ignore')
    slots[2].download_button('ZIP (tablolar ve ayarlar)', _zip(bundle), base + '.zip', key='gt_mv_zip', on_click='ignore')
    _references(REFERENCES[:3])


def _multivariate_results(result, data, columns, score, dimension):
    displayed(result)
    st.divider()
    plan, names = result['plan'], result['dimensions']
    tabs = st.tabs(['5. G çalışması ve ANOVA', '6. Varyans ve kovaryans bileşenleri', '7. Boyutlar ve bileşik puan', '8. D çalışması', '9. Raporlar'])
    order = [t for t in result['components']]
    with tabs[3]:
        _say('Düzey sayılarını değiştirdiğinizde boyut ve bileşik puan katsayıları yeniden hesaplanır.')
        sizes = {n: {} for n in names}
        for f in [f for f in plan['facets'] if f != 'p']:
            if f in result['independent']:
                for slot, n in zip(st.columns(len(names)), names):
                    sizes[n][f] = int(slot.number_input(f'{f} — {O.FACETS[f]}: {n}', 1, 10_000, result['sizes'][n][f], key=f'gt_mv_n_{f}_{n}'))
            else:
                value = int(st.number_input(f'{f} — {O.FACETS[f]}: bütün boyutlar', 1, 10_000, result['sizes'][names[0]][f], key=f'gt_mv_n_{f}'))
                for n in names:
                    sizes[n][f] = value
        planned = result
        if any(sizes[n][f] != result['sizes'][n][f] for n in names for f in sizes[n]):
            planned = G.multivariate(data, result['settings']['design'], columns, score, dimension, tuple(result['settings']['independent']),
                                     result['settings']['weights'], sizes)
        _mv_coefficients(planned, 'Karar çalışması')
    tables = {}
    with tabs[0]:
        for n in names:
            _table(f'ANOVA tablosu: {n}', O.anova_table({'anova': result['anova'][n]}), numeric=('Kareler toplamı', O.DF, 'Kareler ortalaması'))
            tables[f'ANOVA {n}'] = result['anova'][n].rename(columns={'source': O.SOURCE, 'df': O.DF, 'ss': 'Kareler toplamı',
                                                                      'ms': 'Kareler ortalaması', 'ems': 'Beklenen kareler ortalaması'}).reset_index(drop=True)
    with tabs[1]:
        for t in order:
            label = plan['labels'][t]
            _table(f'σ² ve kovaryans bileşenleri: {label}', _matrix(result['components'][t]))
            tables[f'Bileşen {label}'.replace(':', ' ').replace(',', ' ')] = result['components'][t].rename_axis('Boyut').reset_index()
        if result['adjusted']:
            _note(f'Negatif varyans kestirimi: {", ".join(result["adjusted"])}. Ham matris korunur; katsayılarda ilgili varyans ve kovaryanslar 0 alınır.')
    with tabs[2]:
        _table('Evren puanı kovaryans matrisi', _matrix(result['universe']))
        if result['correlation'] is not None:
            _table('Evren puanları arasındaki korelasyonlar', _matrix(result['correlation'], 4))
            tables['Evren puanı korelasyonları'] = result['correlation'].rename_axis('Boyut').reset_index()
        _mv_coefficients(result, 'G çalışması')
    with tabs[4]:
        for k, name in (('universe', 'Evren puanı kovaryansları'), ('relative', 'Bağıl hata kovaryansları'), ('absolute', 'Mutlak hata kovaryansları')):
            tables[name] = result[k].rename_axis('Boyut').reset_index()
        labels = {**O.SHORT, 'dimension':'Boyut', 'weight':'Ağırlık'}
        tables['Boyut katsayıları'] = result['profile'].rename(columns=labels)
        tables['D çalışması'] = planned['profile'].rename(columns=labels)
        for title, analysis in [('G', result), ('D', planned)]:
            if analysis['composite']:
                tables[title + ' — Bileşik puan'] = pd.DataFrame([{O.SHORT.get(k,k): v for k, v in analysis['composite'].items() if k != 'share'}])
            tables[title + ' — Matris denetimi'] = pd.DataFrame([analysis['valid']]).rename(columns={'universe':'Evren puanı','relative':'Bağıl hata','absolute':'Mutlak hata'})
        _mv_downloads(tables, {**result['settings'], 'sizes': sizes}, [
            f'Ölçme deseni: {result["settings"]["design"].replace(" x ", " × ")}', f'Boyut sayısı: {len(names)}', f'Gözlem sayısı: {result["observations"]}',
            'Kestirim: ANOVA ve beklenen çarpım ortalamaları'])


def _mv_coefficients(result, stage):
    p = result['profile']
    frame = pd.DataFrame({'Boyut': p.dimension, 'Ağırlık': O._column(p.weight, 4)})
    for key in (*O.RATIOS, 'universe', 'relative_error', 'absolute_error'):
        frame[O.SHORT[key]] = O._column(p[key], 4 if key in ('g', 'phi') else max(O._decimals(p[key]), 3))
    _table(f'Boyutların hata varyansları ve katsayıları ({stage})', frame)
    c = result['composite']
    if c is None:
        _note('Evren puanı matrisi geçersiz veya bileşik varyans pozitif değil. Bileşik puan katsayıları hesaplanmadı.')
        return
    rows = [{'Ölçüt': name, 'Bileşik puan': O.number(c[key], 4)} for key, name in O.QUANTITIES if key in c]
    _table(f'Bileşik puanın hata varyansları ve katsayıları ({stage})', pd.DataFrame(rows))
    if 'g' not in c or 'phi' not in c:
        st.warning(essential('Hata kovaryans matrislerinden biri pozitif yarı tanımlı değil; ona dayanan katsayı hesaplanmadı.'))


# ------------------------------------------------------------------ page
@capture_view
def render(data, item_cols=()):
    _relabel()
    st.header(PAGE)
    gtheory_runtime.render()
    page = CTX.get()
    if page is not None:
        page['gt_start'] = len(page['tables']), len(page['figures'])
    example = st.session_state.pop('_example_g_run', False)
    with st.container(border=True):
        st.markdown('#### 1. Veri hazırlama')
        form = st.radio('Veri biçimi', [LONG, WIDE, MULTI], key='gt_format', horizontal=True)
        _say({LONG: 'Her satır tek bir puandır; birey ve yüzey kimlikleri ayrı sütunlardadır. Puanı boş satırlar eksik hücre sayılır.',
              WIDE: 'Her satır bir birey, her madde ayrı bir sütundur.',
              MULTI: 'Her satır tek bir puandır; puanın ait olduğu alt test veya boyut ayrı bir sütundadır.'}[form])
        wide = form == WIDE
        source = data
        if wide:
            try:
                source = _wide(data, item_cols)
            except G.GTheoryError as exc:
                st.session_state.pop('gt_result', None)
                st.warning(essential(str(exc)))
                return
    if form == MULTI:
        st.session_state.pop('gt_result', None)
        _multivariate(data, example)
        return
    try:
        with st.container(border=True):
            st.markdown('#### 2. Desen seçimi')
            left, right = st.columns([3, 2])
            with left:
                design, spec, replicated = _design_step(wide)
                plan = G._design_plan(spec, replicated=replicated)
                effects = [plan['labels'][t] for t in plan['components']]
                _say('Modeldeki etkiler: ' + ', '.join(f'`{e}`' for e in effects) + '. İki nokta yuvalanmayı, `e` artık hatayı gösterir.')
            with right:
                _figure('Ölçme deseninin etkileri', O.design_figure(plan))
        with st.container(border=True):
            st.markdown('#### 3. Yüzeylerin tanımlanması')
            columns, score, fixed, scope = _facet_step(source, plan, wide)
        with st.container(border=True):
            st.markdown('#### 4. Kestirim yöntemi')
            estimators, moment, level, profile = _estimation_step()
    except G.GTheoryError as exc:
        st.session_state.pop('gt_result', None)
        st.warning(essential(str(exc)))
        return
    options = dict(estimators=estimators, moment_method=moment, fixed=fixed, replicated=replicated, scope=scope, level=level, profile=profile)
    st.caption(f'{len(data)} × {len(data.columns)} · {score} · ' + ', '.join(f'{f} = {c}' for f,c in columns.items()))
    _reset(fingerprint(data, (form, spec, columns, score, options, st.session_state.get('gt_wide_items') if wide else ())))
    if st.button('G çalışmasını çalıştır', type='primary', key='gt_run', disabled=not estimators) or example:
        st.session_state.pop('gt_result', None)
        try:
            with st.spinner('Varyans bileşenleri kestiriliyor…'):
                st.session_state['gt_result'] = G.analyze(source, spec, columns, score, **options)
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            st.error(str(exc))
    result = st.session_state.get('gt_result')
    if result:
        _show(result, source, columns, score, design)
