"""Tables, figures, interpretation and the R script of a generalizability analysis.

Nothing is estimated here: every number is read from the result of ``core.gtheory``.
Canonical text is Turkish; the presentation layer supplies the English version.
"""
import json
import math

import numpy as np
import pandas as pd

ANOVA, REML = 'ANOVA', 'REML'
FACETS = {'p': 'Birey', 'i': 'Madde / görev', 'r': 'Puanlayıcı', 'o': 'Ölçüm zamanı', 't': 'Ek yüzey', 'rep': 'Tekrar'}
METHODS = {'classical': 'Klasik ANOVA (dengeli desen)', 'henderson1': 'Henderson I (dengesiz desen)',
           'henderson3': 'Henderson III, ardışık (dengesiz desen)', REML: 'REML'}
SOURCE, DF, BLANK = 'Varyans kaynağı', 'Serbestlik derecesi (sd)', '—'
BLUE, ORANGE, INK, MUTED, GRID = '#0284C7', '#C2410C', '#1E293B', '#64748B', '#E2E8F0'


# ------------------------------------------------------------------ numbers
def _decimals(values):
    values = np.abs([v for v in values if v is not None and np.isfinite(v)])
    top = values.max() if len(values) else 0
    return 4 if top == 0 or top >= 1e-2 and top < 100 else 6 if top < 1e-2 else 3 if top < 1000 else 2


def number(value, decimals=4):
    """Fixed decimals; very small and very large magnitudes in scientific notation, never a false zero."""
    if value is None or not np.isfinite(value):
        return BLANK
    if value and (abs(value) < 10. ** -decimals or abs(value) >= 1e9):
        return f'{value:.3e}'
    return f'{value:.{decimals}f}'


def _column(values, decimals=None):
    values = [None if v is None else float(v) for v in values]
    d = _decimals(values) if decimals is None else decimals
    return [number(v, d) for v in values]


# ------------------------------------------------------------------ tables (display text)
def structure_table(result, columns):
    counts = result['counts'].set_index('facet')
    rows = []
    for f, row in counts.iterrows():
        rows.append({'Yüzey': f'{f} — {FACETS.get(f, f)}', 'Sütun': str(columns.get(f, f)), 'Düzey sayısı': str(int(row.levels)),
                     'Birey başına düzey': BLANK if f in result['plan']['closure']['p'] else f'{row.per_person:.2f}'.rstrip('0').rstrip('.'),
                     'Yuvalandığı yüzey': row.nested_in or BLANK, 'Tür': 'Ölçme nesnesi' if f == 'p' else 'Sabit' if row.fixed else 'Rastgele'})
    return pd.DataFrame(rows)


def anova_table(estimate):
    a = estimate['anova']
    return pd.DataFrame({SOURCE: a.source.tolist(), 'Kareler toplamı': _column(a.ss), DF: [str(v) for v in a.df],
                         'Kareler ortalaması': _column(a.ms.where(a.ms.notna(), None)),
                         'Beklenen kareler ortalaması': [e or BLANK for e in a.ems]})


def component_table(estimate, level, estimator):
    t = estimate['table']
    out = pd.DataFrame({SOURCE: t.source.tolist(), 'Varyans kestirimi': _column(t.raw)})
    if (t.raw < 0).any():
        out['Katsayılarda kullanılan'] = _column(t.used, _decimals(t.raw))
    out['Toplam varyans (%)'] = _column(t.percent, 2)
    if 'se' in t:
        out['Standart hata'] = _column(t.se)
    if 'lower' in t:
        d = _decimals(t.raw)
        limit = lambda v: number(v, d if abs(v) < 1000 else 0)
        out[f'%{100 * level:g} güven aralığı'] = [f'[{limit(a)}, {limit(b)}]' if np.isfinite(b) else BLANK for a, b in zip(t.lower, t.upper)]
        if 'df_approx' in t:
            out['Yaklaşık sd'] = [f'{v:.1f}' if np.isfinite(u) else BLANK for v, u in zip(t.df_approx, t.upper)]
    return out


QUANTITIES = (('universe', 'Evren puanı varyansı'), ('relative_error', 'Bağıl hata varyansı'), ('absolute_error', 'Mutlak hata varyansı'),
              ('relative_sem', 'Bağıl ölçmenin standart hatası'), ('absolute_sem', 'Mutlak ölçmenin standart hatası'),
              ('g', 'Genellenebilirlik katsayısı (Eρ²)'), ('phi', 'Güvenirlik katsayısı (Φ)'))


def coefficient_table(result):
    ready = {m: e['coefficients'] for m, e in result['estimates'].items() if e['coefficients']}
    if not ready:
        return None
    rows = []
    for key, name in QUANTITIES:
        d = 4 if key in ('g', 'phi') else _decimals([c[key] for c in ready.values()])
        rows.append({'Ölçüt': name, **{m: number(c[key], d) for m, c in ready.items()}})
    for key, name in (('g_se', 'Eρ² standart hatası (delta yöntemi)'), ('phi_se', 'Φ standart hatası (delta yöntemi)')):
        if any(key in c for c in ready.values()):
            rows.append({'Ölçüt': name, **{m: number(c.get(key), 4) for m, c in ready.items()}})
    if any('g_lower' in c for c in ready.values()):
        rows.append({'Ölçüt': f'Eρ² %{100 * result["level"]:g} güven aralığı (tam F)',
                     **{m: f'[{c["g_lower"]:.4f}, {c["g_upper"]:.4f}]' if 'g_lower' in c else BLANK for m, c in ready.items()}})
    return pd.DataFrame(rows)


ROLES = {'universe': 'Evren puanı', 'relative': 'Bağıl ve mutlak hata', 'absolute': 'Yalnız mutlak hata', 'stratum': 'Katman farkı (hata değil)'}


def budget_table(result, estimator, role):
    """Contribution of each component to universe-score and error variance at the D design in ``result['sizes']``."""
    plan, table = result['plan'], result['estimates'][estimator]['table']
    person = set(plan['closure']['p'])
    share, divisor = {}, {}
    for t in table.index:
        members = set(plan['source_facets'].get(t, t.split(':'))) - person
        divisor[t] = int(np.prod([result['sizes'][f] for f in members])) if members else 1
        share[t] = table.used[t] / divisor[t]
    total = {k: sum(share[t] for t in table.index if role[t] in v) for k, v in
             (('relative', ('relative',)), ('absolute', ('relative', 'absolute')))}
    part = lambda t, kind, kinds: number(100 * share[t] / total[kind], 2) if role[t] in kinds and total[kind] > 0 else BLANK
    d = _decimals(share.values())
    return pd.DataFrame([{SOURCE: table.source[t], 'Rolü': ROLES[role[t]], 'Bölen': str(divisor[t]), 'Ortalama puana katkı': number(share[t], d),
                          'Bağıl hatadaki pay (%)': part(t, 'relative', ('relative',)),
                          'Mutlak hatadaki pay (%)': part(t, 'absolute', ('relative', 'absolute'))} for t in table.index])


def decision_table(frame, facets, keys=None):
    """D-study rows with numeric columns, rounded to the displayed precision."""
    out = pd.DataFrame({size_label(f): frame[f].astype(int) for f in facets})
    for key in keys or RATIOS + ('relative_error', 'absolute_error'):
        out[SHORT[key]] = frame[key].round(4 if key in ('g', 'phi') else max(_decimals(frame[key]), 4))
    for key, name in (('observations', 'Toplam gözlem'), ('cost', COST)):
        if key in frame:
            whole = (frame[key] == frame[key].round()).all()
            out[name] = frame[key].astype('int64') if whole else frame[key].round(2)
    return out.reset_index(drop=True)


SHORT = {'universe': 'Evren puanı varyansı', 'relative_error': 'Bağıl hata varyansı', 'absolute_error': 'Mutlak hata varyansı',
         'relative_sem': 'Bağıl SEM', 'absolute_sem': 'Mutlak SEM', 'g': 'Eρ²', 'phi': 'Φ'}
COST, RATIOS = 'Toplam maliyet', ('g', 'phi', 'relative_sem', 'absolute_sem')
size_label = lambda f: f'n′({f})'


def required_table(frame, criterion):
    name = 'Eρ²' if criterion == 'g' else 'Φ'
    return pd.DataFrame([{'Yüzey': f'{r.facet} — {FACETS.get(r.facet, r.facet)}', 'Mevcut düzey': str(int(r.current)),
                          'Gerekli en az düzey': str(int(r.required)) if pd.notna(r.required) else 'Arama sınırında bulunamadı',
                          f'Bu düzeyde {name}': number(r.coefficient, 4), f'1000 düzeyde {name}': number(r.largest, 4)}
                         for r in frame.itertuples()])


PROFILE_MESSAGES = {
    'ML': 'Profil aralıkları ayrı en çok olabilirlik (ML) kestirimlerine aittir. REML katsayıları değişmez.',
    'REML_gate': 'REML sınır veya yakınsama denetimi nedeniyle profil aralıkları verilmedi.',
    'ML_gate': 'ML çözümü veya profil sınırları doğrulanamadığı için aralık verilmedi.',
    'refined': 'REML çözümü iyileştirildi. İlk uyumdan profil aralığı aktarılmadı.',
}


def profile_table(estimate):
    level = estimate['diagnostics']['profile_level']
    return estimate['ml_profile'].rename(columns={
        'source': SOURCE, 'ml': 'ML varyans kestirimi', 'lower': f'%{level*100:g} GA alt',
        'upper': f'%{level*100:g} GA üst'}).reset_index(drop=True)


def diagnostics_table(result):
    rows = [('Gözlem sayısı', str(result['observations'])), ('Puanı eksik satır', str(result['missing'])),
            ('Desen dengesi', 'Dengeli' if result['balanced'] else 'Dengesiz')]
    a, r = (result['estimates'].get(m) for m in (ANOVA, REML))
    if a:
        negative = [s for s, v in zip(a['table'].source, a['table'].raw) if v < 0]
        rows += [('ANOVA yöntemi', METHODS[a['method']]), ('ANOVA: negatif bileşenler', ', '.join(negative) or 'Yok')]
    if r:
        d = r['diagnostics']
        rows += [('REML: sıfır sınırındaki bileşenler', ', '.join(d['boundary']) or 'Yok'),
                 ('REML: optimuma uzaklık (standart hata birimi)', number(d['newton_decrement'], 6)),
                 ('REML: kısıtlı log-olabilirlik', number(d['loglik'], 3))]
        if d.get('profile_requested') is not None:
            rows += [('İstenen güven düzeyi', f"{100*d['profile_requested']:g}%"),
                     ('ML profil aralıkları', PROFILE_MESSAGES[d['profile_status']])]
            if d['profile_level'] is not None:
                rows.append(('Hesaplanan güven düzeyi', f"{100*d['profile_level']:g}%"))
        if d.get('scoring_steps'):
            rows.append(('REML: lme4 çözümünden sonra ek Fisher puanlama adımı', str(d['scoring_steps'])))
    return pd.DataFrame(rows, columns=['Ölçüt', 'Değer'])


def full_tables(result, columns, decisions=None):
    """Unrounded tables for spreadsheets and CSV files."""
    level = f'%{100 * result["level"]:g}'
    out = {'Veri yapısı': structure_table(result, columns)}
    for m, e in result['estimates'].items():
        t = e['table']
        if m == ANOVA:
            a = e['anova']
            out['ANOVA'] = pd.DataFrame({SOURCE: a.source, 'Kareler toplamı': a.ss, DF: a.df, 'Kareler ortalaması': a.ms,
                                         'Beklenen kareler ortalaması': a.ems}).reset_index(drop=True)
            ems = e['ems'].rename(columns=result['plan']['labels'], index=result['plan']['labels'])
            out['EMS katsayıları'] = ems.add_prefix('σ²(').rename(columns=lambda c: c + ')').rename_axis(SOURCE).reset_index()
        if e.get('ml_profile') is not None:
            out['ML profil aralıkları'] = profile_table(e)
        names = {'source': SOURCE, 'raw': 'Varyans kestirimi', 'used': 'Katsayılarda kullanılan', 'percent': 'Toplam varyans (%)',
                 'se': 'Standart hata', 'df_approx': 'Yaklaşık sd', 'lower': f'{level} GA alt', 'upper': f'{level} GA üst'}
        out['ANOVA bileşenleri' if m == ANOVA else 'REML bileşenleri'] = t[[c for c in names if c in t]].rename(columns=names).reset_index(drop=True)
    ready = {m: e['coefficients'] for m, e in result['estimates'].items() if e['coefficients']}
    if ready:
        extra = (('g_se', 'Eρ² standart hatası (delta yöntemi)'), ('phi_se', 'Φ standart hatası (delta yöntemi)'),
                 ('g_lower', f'Eρ² {level} GA alt (tam F)'), ('g_upper', f'Eρ² {level} GA üst (tam F)'))
        out['Katsayılar'] = pd.DataFrame([{'Ölçüt': n, **{m: c.get(k, np.nan) for m, c in ready.items()}} for k, n in QUANTITIES + extra
                                          if any(k in c for c in ready.values())])
    out['Tanılama'] = diagnostics_table(result)
    for name, frame in (decisions or {}).items():
        if frame.empty:
            continue
        facets = [c for c in frame.columns if c in ('i', 'r', 'o', 't', 'rep', 'p')]
        out[name] = frame.rename(columns={**{f: size_label(f) for f in facets}, **SHORT, 'observations': 'Toplam gözlem', 'cost': 'Toplam maliyet'})
    return out


# ------------------------------------------------------------------ interpretation
def interpretation(result, estimator, target, role):
    """Short statements that carry the estimated values; no generic quality labels."""
    e = result['estimates'][estimator]
    t, c = e['table'], e['coefficients']
    lines = []
    if c is None:
        return [e['reason']]
    main = [k for k in t.index if role[k] == 'universe']
    lines.append(f'Bireyler arasındaki evren puanı farkları toplam değişkenliğin %{t.percent[main].sum():.1f} kadarını açıklıyor.')
    person = set(result['plan']['closure']['p'])
    share = {}
    for k in t.index:
        if role[k] in ('relative', 'absolute'):
            members = set(result['plan']['source_facets'].get(k, k.split(':'))) - person
            share[k] = t.used[k] / np.prod([result['sizes'][f] for f in members])
    if share and c['absolute_error'] > 0:
        top = max(share, key=share.get)
        lines.append(f'Mutlak hatanın en büyük kaynağı {t.source[top]}: hata varyansının %{100 * share[top] / c["absolute_error"]:.1f} kadarı.')
    lines.append(f'Bireyleri birbirine göre sıralayan kararlar için Eρ²: {c["g"]:.3f}, bağıl SEM: {number(c["relative_sem"], 3)} puan.')
    lines.append(f'Mutlak düzeye veya ölçüte dayalı kararlar için Φ: {c["phi"]:.3f}, mutlak SEM: {number(c["absolute_sem"], 3)} puan.')
    met = [n for n, k in (('Eρ²', 'g'), ('Φ', 'phi')) if c[k] >= target]
    lines.append(f'Hedef {target:.2f}: ' + ('Eρ² ve Φ hedefi karşılıyor.' if len(met) == 2 else
                                          'Eρ² hedefi karşılıyor, Φ karşılamıyor.' if met else 'Eρ² ve Φ hedefin altında.'))
    return lines


# ------------------------------------------------------------------ figures
def _axes(width=6.8, height=3.8, columns=1):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, columns, figsize=(width, height), sharey=columns > 1, squeeze=False)
    for ax in axes[0]:
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#CBD5E1')
        ax.tick_params(colors=INK, labelsize=9, length=0)
        ax.set_axisbelow(True)
    return fig, list(axes[0])


def variance_figure(result):
    """Share of every component in total variance, both estimators side by side."""
    estimates = result['estimates']
    labels = next(iter(estimates.values()))['table'].source.tolist()
    fig, (ax,) = _axes(6.8, 1.4 + .5 * len(labels))
    y, step = np.arange(len(labels)), .36
    for n, (m, e) in enumerate(estimates.items()):
        offset = (n - (len(estimates) - 1) / 2) * (step + .04)
        values = e['table'].percent.to_numpy(float)
        ax.barh(y + offset, values, step, color={ANOVA: BLUE, REML: ORANGE}[m], label=m)
        for yy, v in zip(y + offset, values):
            ax.text(v + .8, yy, f'{v:.1f}', va='center', fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(e['table'].percent.max() for e in estimates.values()) * 1.15, 5))
    ax.xaxis.grid(True, color=GRID)
    ax.set_xlabel('Toplam varyans (%)', color=INK)
    if len(estimates) > 1:
        ax.legend(frameon=False, fontsize=9, loc='lower right')
    fig.tight_layout()
    return fig


def _panels(frame, x, by):
    if by is None:
        return [(None, frame)]
    levels = sorted(frame[by].unique())
    if len(levels) > 3:
        levels = [levels[0], levels[len(levels) // 2], levels[-1]]
    return [(v, frame[frame[by] == v]) for v in levels]


def _decision_figure(frame, x, by, series, ylabel, target=None):
    panels = _panels(frame, x, by)
    fig, axes = _axes(6.8 if len(panels) == 1 else 3.1 * len(panels) + .8, 3.6, len(panels))
    for ax, (value, part) in zip(axes, panels):
        part = part.sort_values(x)
        for key, name, color, marker in series:
            ax.plot(part[x], part[key], color=color, lw=2, marker=marker, ms=6, label=name)
        if target is not None:
            ax.axhline(target, color=MUTED, lw=1, ls=(0, (4, 3)))
            ax.annotate(f'Hedef = {target:.2f}', (1, target), xycoords=('axes fraction', 'data'), ha='right', va='bottom', fontsize=8, color=MUTED)
        ax.set_xticks(sorted(part[x].unique()) if part[x].nunique() <= 10 else np.unique(np.linspace(part[x].min(), part[x].max(), 6).astype(int)))
        ax.yaxis.grid(True, color=GRID)
        ax.set_xlabel(size_label(x), color=INK)
        if value is not None:
            ax.text(.5, 1.0, f'{size_label(by)} : {value}', transform=ax.transAxes, ha='center', va='bottom', fontsize=9, color=INK)
    axes[0].set_ylabel(ylabel, color=INK)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=9, loc='upper right', ncols=2, bbox_to_anchor=(.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .95))
    return fig


def coefficient_figure(frame, x, by, target):
    fig = _decision_figure(frame, x, by, (('g', 'Eρ²', BLUE, 'o'), ('phi', 'Φ', ORANGE, 's')), 'Katsayı', target)
    low = min(frame[['g', 'phi']].min().min(), target)
    fig.axes[0].set_ylim(max(0, math.floor(low * 10 - .5) / 10), 1.02)
    return fig


def sem_figure(frame, x, by):
    fig = _decision_figure(frame, x, by, (('relative_sem', 'Bağıl SEM', BLUE, 'o'), ('absolute_sem', 'Mutlak SEM', ORANGE, 's')), 'Puan birimi')
    fig.axes[0].set_ylim(bottom=0)
    return fig


def _circles(facets, closure):
    """Circles whose overlaps are the effects of the design (two or three facets)."""
    parents = {f: set(closure[f]) - {f} for f in facets}
    depth = {f: len(parents[f]) for f in facets}
    if len(facets) == 2:
        a, b = facets
        child = next((f for f in facets if parents[f]), None)
        if child is None:
            return {a: (-.55, 0, 1.), b: (.55, 0, 1.)}
        other = a if child == b else b
        return {other: (0, 0, 1.25), child: (.25, -.2, .68)}
    if sorted(depth.values()) == [0, 1, 2]:                                       # one chain
        outer, middle, inner = sorted(facets, key=depth.get)
        return {outer: (0, 0, 1.45), middle: (.2, -.18, 1.), inner: (.4, -.36, .52)}
    if max(depth.values()) == 2:                                                 # nested in a crossing
        child = max(facets, key=depth.get)
        a, b = [f for f in facets if f != child]
        return {a: (-.6, 0, 1.25), b: (.6, 0, 1.25), child: (0, 0, .42)}
    if max(depth.values()) == 1 and sum(depth.values()) == 1:                     # nested pair crossed with a third facet
        child = next(f for f in facets if parents[f])
        parent = next(iter(parents[child]))
        third = next(f for f in facets if f not in (child, parent))
        return {parent: (-.45, 0, 1.25), child: (-.2, -.12, .72), third: (.85, 0, 1.15)}
    if sum(depth.values()) == 2:                                                 # two facets nested in the same facet
        parent = next(f for f in facets if not parents[f])
        a, b = [f for f in facets if f != parent]
        return {parent: (0, 0, 1.5), a: (-.4, -.1, .75), b: (.4, -.1, .75)}
    return {facets[0]: (0, .55, 1.05), facets[1]: (-.6, -.42, 1.05), facets[2]: (.6, -.42, 1.05)}


def design_figure(plan):
    """Venn diagram for two or three facets; levels of the effect lattice for more."""
    fig, (ax,) = _axes(5.2, 3.4)
    ax.set_axis_off()
    facets, labels = plan['facets'], plan['labels']
    colors = dict(zip(['p', *[f for f in facets if f != 'p']], [BLUE, ORANGE, '#7C3AED', '#4D7C0F', '#BE185D']))
    effects = {frozenset(t.split(':')): labels[t] for t in plan['random_terms'] + plan['fixed_terms']}
    effects[frozenset(facets)] = labels[plan['residual']] if not plan['replicated'] else effects[frozenset(facets)]
    if len(facets) <= 3:
        import matplotlib.pyplot as plt
        circles = _circles(facets, plan['closure'])
        gx, gy = np.meshgrid(np.linspace(-2.2, 2.2, 260), np.linspace(-1.9, 1.9, 230))
        inside = {f: np.hypot(gx - x, gy - y) - r for f, (x, y, r) in circles.items()}
        margin = np.min(np.abs(np.stack(list(inside.values()))), 0)
        for f, (x, y, r) in circles.items():
            ax.add_patch(plt.Circle((x, y), r, fc=colors[f], ec=colors[f], alpha=.13, lw=0))
            ax.add_patch(plt.Circle((x, y), r, fc='none', ec=colors[f], lw=2, ls=(0, (4, 2)) if f in plan['fixed'] else '-'))
        for group, text in effects.items():
            region = np.all([(inside[f] < 0) == (f in group) for f in facets], 0)
            if region.any():
                k = np.argmax(np.where(region, margin, -1))
                ax.text(gx.flat[k], gy.flat[k], text, ha='center', va='center', fontsize=17 if len(text) < 4 else 14 if len(text) < 6 else 11, color=INK)
        for axis, k in ((ax.set_xlim, 0), (ax.set_ylim, 1)):
            axis(min(c[k] - c[2] for c in circles.values()) - .05, max(c[k] + c[2] for c in circles.values()) + .05)
        ax.set_aspect('equal')
    else:
        rows = {}
        for group in sorted(effects, key=lambda g: (len(g), [facets.index(f) for f in facets if f in g])):
            rows.setdefault(len(group), []).append(group)
        place = {}
        for level, groups in rows.items():
            for n, group in enumerate(groups):
                place[group] = ((n + 1) / (len(groups) + 1), len(facets) - level)
        for group, (x, y) in place.items():
            for other, (x2, y2) in place.items():
                if group < other and not any(group < m < other for m in place):
                    ax.plot([x, x2], [y, y2], color='#CBD5E1', lw=1, zorder=1)
        for group, (x, y) in place.items():
            ax.text(x, y, effects[group], ha='center', va='center', fontsize=13, color=INK, zorder=2,
                    bbox=dict(boxstyle='round,pad=.35', fc='white', ec=colors['p'] if 'p' in group else MUTED, lw=1.4))
        ax.set_xlim(0, 1)
        ax.set_ylim(-.4, len(facets) - .6)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Word report
def word_report(method, findings, tables, figures, references, rows=60):
    """Academic report of the tables and figures shown on the page, in the platform's Word layout."""
    import io
    from docx import Document
    from docx.shared import Inches
    from reports.academic_docx import standardize_document
    doc = Document()
    doc.add_heading('Yöntem ve kestirim ayarları', 1)
    for line in method:
        doc.add_paragraph(line)
    doc.add_heading('Bulgular', 1)
    for line in findings:
        doc.add_paragraph(line, 'List Bullet')
    doc.add_heading('Tablolar', 1)
    for n, (title, frame) in enumerate(tables, 1):
        doc.add_paragraph(f'Tablo {n}. {title}')
        shown = frame.head(rows)
        table = doc.add_table(rows=1, cols=len(frame.columns))
        for cell, name in zip(table.rows[0].cells, frame.columns):
            cell.text = str(name)
        for values in shown.itertuples(index=False):
            for cell, value in zip(table.add_row().cells, values):
                cell.text = number(value) if isinstance(value, float) else str(value)
        if len(frame) > rows:
            doc.add_paragraph(f'Not. {len(frame) - rows} satır belge boyutu nedeniyle gösterilmedi; tamamı Excel dosyasındadır.')
    doc.add_heading('Şekiller', 1)
    for n, (title, png) in enumerate(figures, 1):
        doc.add_paragraph(f'Şekil {n}. {title}')
        doc.add_picture(io.BytesIO(png), width=Inches(5.6))
    doc.add_heading('Kaynaklar', 1)
    for reference in references:
        doc.add_paragraph(reference.replace('*', ''))
    standardize_document(doc)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


# ------------------------------------------------------------------ R script
R_TEMPLATE = r'''# {title}
# {purpose}
# {needs}

settings <- {settings}
options(digits=16)
print(settings[c("level","profile","profile_status","profile_level")])
{data}

# ---- {s_model}
facets <- settings$facets; parents <- settings$parents; fixed <- settings$fixed
up <- function(f) unique(c(f, unlist(lapply(parents[[f]], up))))
subsets <- lapply(seq_len(2^length(facets) - 1), function(m) facets[bitwAnd(m, 2^(seq_along(facets) - 1)) > 0])
effects <- Filter(function(s) setequal(s, unique(unlist(lapply(s, up)))), subsets)
effects <- effects[order(lengths(effects), vapply(effects, function(s) paste(match(s, facets), collapse = ""), ""))]
key <- function(s) paste(s, collapse = ":"); full <- key(facets)
fitted <- if (settings$replicated) effects else Filter(function(s) key(s) != full, effects)
is_fixed <- vapply(fitted, function(s) all(s %in% fixed), NA)
residual <- if (settings$replicated) "residual" else full
d <- d[!is.na(d$score), ]; for (f in facets) d[[f]] <- factor(d[[f]])
n <- nrow(d); y <- (d$score - mean(d$score)) / sqrt(mean((d$score - mean(d$score))^2)); unit <- mean((d$score - mean(d$score))^2)
code <- lapply(setNames(fitted, vapply(fitted, key, "")), function(s) as.integer(interaction(d[s], drop = TRUE)))
random <- names(code)[!is_fixed]; components <- c(random, residual)

# ---- {s_anova}
variance <- list()
if (settings$anova) {{
if (settings$moment_method == "henderson3") {{
  basis <- matrix(1 / sqrt(n), n, 1); ss <- df <- numeric(); E <- NULL
  for (t in c(names(code)[is_fixed], random)) {{
    Z <- model.matrix(~ 0 + factor(code[[t]])); q <- qr(cbind(basis, Z), tol = 1e-9); Q <- qr.Q(q)[, seq_len(q$rank), drop = FALSE]
    new <- Q[, seq_len(q$rank) > ncol(basis), drop = FALSE]; ss[t] <- sum(crossprod(new, y)^2); df[t] <- ncol(new)
    E <- rbind(E, vapply(random, function(b) sum(rowsum(new, code[[b]])^2), 0)); basis <- cbind(basis, new)
  }}
  ss[residual] <- sum(y^2) - sum(ss); df[residual] <- n - 1 - sum(df); E <- rbind(E, 0)
}} else {{
  square <- function(t) sum(rowsum(y, code[[t]])^2 / as.vector(table(code[[t]])))
  trace <- function(t, b) {{ m <- table(code[[t]], code[[b]]); sum(m^2 / rowSums(m)) }}
  mean_part <- vapply(random, function(b) sum(table(code[[b]])^2) / n, 0); ss <- df <- numeric(); E <- NULL
  for (j in seq_along(fitted)) {{ t <- names(code)[j]
    below <- which(vapply(fitted[seq_len(j - 1)], function(s) all(s %in% fitted[[j]]), NA))
    ss[t] <- square(t) - sum(ss[below]); df[t] <- max(code[[t]]) - 1 - sum(df[below])
    E <- rbind(E, vapply(random, function(b) trace(t, b), 0) - mean_part - (if (length(below)) colSums(E[below, , drop = FALSE]) else 0)) }}
  ss[residual] <- sum(y^2) - sum(ss); df[residual] <- n - 1 - sum(df); E <- rbind(E, n - mean_part - colSums(E))
}}
E <- cbind(E, df); dimnames(E) <- list(names(ss), components)
anova_table <- data.frame(SS = ss * unit, df = df, MS = ss / df * unit)
variance <- list(ANOVA = solve(E[components, components], ss[components]) * unit)
cat("\n{s_anova}\n"); print(rbind(anova_table, Total=c(sum(y^2)*unit,n-1,NA)))
cat("\nE(MS)\n"); print(E / df)
}}

# ---- {s_reml}
if (settings$reml) {{
  if (!requireNamespace("lme4", quietly = TRUE)) stop("{need_lme4}")
  if (packageVersion("lme4") != "{lme4}") stop("lme4 ", packageVersion("lme4"), " / {lme4}")
  g <- as.data.frame(code); names(g) <- paste0("g", seq_along(code)); g$y <- y
  term <- ifelse(is_fixed, paste0("factor(", names(g)[seq_along(code)], ")"), paste0("(1 | ", names(g)[seq_along(code)], ")"))
  fit <- suppressMessages(lme4::lmer(as.formula(paste("y ~ 1 +", paste(term, collapse = " + "))), g, REML = TRUE,
    control = lme4::lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 100000))))
  v <- as.data.frame(lme4::VarCorr(fit)); from <- c(setNames(names(code), names(g)[seq_along(code)]), Residual = residual)
  variance$REML <- setNames(v$vcov, from[as.character(v$grp)])[components] * unit
  if (settings$profile_status=="ML") {{
    stopifnot(!lme4::isSingular(fit), !length(fit@optinfo$conv$lme4$messages),
              settings$profile_level == settings$level)
    ml <- lme4::refitML(fit)
    stopifnot(!lme4::isSingular(ml), !length(ml@optinfo$conv$lme4$messages),
              ml@optinfo$conv$opt==0, min(eigen(ml@optinfo$derivs$Hessian, symmetric=TRUE)$values)>0)
    ci <- withCallingHandlers(confint(profile(ml,which="theta_",signames=FALSE),level=settings$level),
                              warning=function(w) stop(conditionMessage(w)))
    id <- from[ifelse(rownames(ci)=="sigma","Residual",sub("^.*[|]","",rownames(ci)))]
    point <- as.data.frame(lme4::VarCorr(ml))
    centre <- setNames(point$vcov,from[as.character(point$grp)])[id]
    stopifnot(all(is.finite(ci)),setequal(id,components),all(ci>=0),
              all(ci[,1]^2<=centre), all(ci[,2]^2>=centre))
    print(data.frame(ML=centre*unit,lower=ci[,1]^2*unit,upper=ci[,2]^2*unit,row.names=id))
  }}
}}

# ---- {s_coef}
person <- up("p"); across <- settings$scope == "across"
members <- function(t) if (t == "residual") c(facets, "rep") else strsplit(t, ":")[[1]]
role <- vapply(components, function(t) {{ m <- members(t); error <- t == residual || length(setdiff(m, c(person, fixed))) > 0
  if (error) if ("p" %in% m || (across && any(m %in% person))) "relative" else "absolute" else if ("p" %in% m || across) "universe" else "stratum" }}, "")
decision <- function(v, sizes) {{ v <- pmax(v, 0) / vapply(components, function(t) prod(unlist(sizes[setdiff(members(t), person)])), 0)
  u <- sum(v[role == "universe"]); r <- sum(v[role == "relative"]); a <- r + sum(v[role == "absolute"])
  c(universe = u, relative_error = r, absolute_error = a, relative_SEM = sqrt(r), absolute_SEM = sqrt(a), G = u / (u + r), Phi = u / (u + a)) }}
for (m in names(variance)) {{
  cat("\n", m, "\n"); print(data.frame(variance = variance[[m]], percent = 100 * pmax(variance[[m]], 0) / sum(pmax(variance[[m]], 0))), digits = 8)
  if (m %in% unlist(settings$coefficients)) print(decision(variance[[m]], settings$sizes), digits = 8)
}}

# ---- {s_dstudy}
if (length(settings$scenarios)) for (m in settings$coefficients) {{
  grid <- do.call(expand.grid, settings$scenarios); fixed_sizes <- settings$sizes[setdiff(names(settings$sizes), names(grid))]
  cat("\n{s_dstudy} (", m, ")\n", sep = "")
  print(cbind(grid, t(apply(grid, 1, function(z) decision(variance[[m]], c(as.list(z), fixed_sizes))))), digits = 6)
}}

# ---- {s_check}
reported <- {reported}
gap <- max(vapply(names(reported), function(m) max(abs(variance[[m]][names(reported[[m]])] - unlist(reported[[m]]))) / sum(pmax(variance[[m]], 0)), 0))
cat("\n{s_check}:", format(gap, digits = 3), "\n")
'''
R_TEXT = {
    'tr': dict(title='Genellenebilirlik kuramı çözümlemesi: R ile yeniden üretim', purpose='Uygulamadaki veri, desen, kestirici ve ayarların aynısını kullanır.',
               needs='Temel R yeterlidir; REML için lme4 paketi gerekir.', s_model='Desen ve etkiler', s_anova='ANOVA ve beklenen kareler ortalaması',
               s_reml='REML varyans bileşenleri', s_coef='Hata varyansları ve katsayılar', s_dstudy='Karar (D) çalışması',
               s_check='Uygulamadaki varyans bileşenlerinden en büyük bağıl fark', need_lme4='REML için lme4 paketi gerekir'),
    'en': dict(title='Generalizability analysis: reproduction in R', purpose='Uses the same data, design, estimator and settings as the application.',
               needs='Base R is sufficient; REML needs the lme4 package.', s_model='Design and effects', s_anova='ANOVA and expected mean squares',
               s_reml='REML variance components', s_coef='Error variances and coefficients', s_dstudy='Decision (D) study',
               s_check='Largest relative difference from the variance components in the application', need_lme4='REML needs the lme4 package')}


def _r(value):
    if isinstance(value, dict):
        return 'list(' + ', '.join(f'`{k}` = {_r(v)}' for k, v in value.items()) + ')'
    if isinstance(value, bool):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value, (list, tuple)):
        return 'c(' + ', '.join(_r(v) for v in value) + ')' if value else 'character()'
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(float(value)) if isinstance(value, (float, np.floating)) else str(int(value))


def _vector(items):
    """c(...) broken between elements, never inside a label."""
    lines = ['']
    for item in items:
        if len(lines[-1]) + len(item) > 150:
            lines.append('')
        lines[-1] += item + ', '
    return 'c(' + '\n'.join(lines).rstrip(', ') + ')'


def analysis_data(data, columns, score):
    """The analysed columns under their facet names; labels as text so that R reads them unchanged."""
    frame = pd.DataFrame({f: data[c].astype(str).to_numpy() for f, c in columns.items()})
    return frame.assign(score=pd.to_numeric(data[score], errors='coerce').to_numpy())


def r_script(result, data, columns, score, scenarios, locale='tr', data_file='data.csv', embed=20_000):
    """Self-contained script: base R for ANOVA and coefficients, lme4 for REML."""
    from core.gtheory import _decision_facets
    plan = result['plan']
    frame = analysis_data(data, columns, score)
    if len(frame) <= embed:
        body = [f'{f} = {_vector(json.dumps(v, ensure_ascii=False) for v in levels)}[{_vector(map(str, code + 1))}]'
                for f, (code, levels) in ((f, pd.factorize(frame[f])) for f in columns)]
        body.append('score = ' + _vector('NA' if pd.isna(v) else repr(float(v)) for v in frame.score))
        loaded = 'd <- data.frame(\n' + ',\n'.join(body) + ')'
    else:
        loaded = f'd <- read.csv("{data_file}", colClasses = c({", ".join(chr(39) + "character" + chr(39) for _ in columns)}, "numeric"))'
    moments = result['estimates'].get(ANOVA)
    diag = result['estimates'].get(REML, {}).get('diagnostics', {})
    settings = dict(level=result['level'], profile=result['settings']['profile'], profile_status=diag.get('profile_status','off'),
                    profile_level=diag.get('profile_level') or 'NA', anova=moments is not None, facets=plan['facets'], parents=plan['parents'], fixed=plan['fixed'], replicated=plan['replicated'], scope=result['scope'],
                    moment_method=moments['method'] if moments else 'henderson3' if plan['fixed'] and not result['balanced'] else 'classical',
                    reml=REML in result['estimates'], coefficients=[m for m,e in result['estimates'].items() if e['coefficients']],
                    sizes=result['sizes'], scenarios={f: [int(x) for x in scenarios.get(f, [result['sizes'][f]])] for f in _decision_facets(plan)})
    reported = {m: {k: float(v) for k, v in e['table'].raw.items()} for m, e in result['estimates'].items()}
    version = result['estimates'][REML]['diagnostics']['versions'].get('lme4_DESCRIPTION', '2.1-0') if REML in result['estimates'] else '2.1-0'
    return R_TEMPLATE.format(settings=_r(settings), data=loaded, reported=_r(reported), lme4=version, **R_TEXT[locale])
