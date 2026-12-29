"""Generalizability Theory for crossed, nested and mixed designs.

One linear model serves every design. An effect is a set of facets that is closed under
nesting, so ``r:i`` is the set {i, r}. For independent random effects

    E(y'Ay) = sum_b s2_b tr(A Z_b Z_b'),   A 1 = 0,

which gives expected mean squares, method-of-moments components (classical ANOVA,
Henderson Methods I and III) and their normal-theory sampling covariance for all designs.
REML is computed by R lme4; this module evaluates the restricted likelihood, its score and
its information independently and accepts an estimate only if it is a stationary point or a
valid boundary point.

References: Cronbach, Gleser, Nanda and Rajaratnam (1972); Henderson (1953); Searle, Casella
and McCulloch (1992); Shavelson and Webb (1991); Brennan (2001).
"""
import itertools
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats

from core.generalizability_designs import specification

ROOT = Path(__file__).resolve().parents[1]
MAX_ROWS = 200_000
MAX_COLUMNS = 2_500          # dense columns for Method III and for the REML information
MAX_CELLS = 15_000_000       # rows x dense columns
CONDITION_LIMIT = 1e10
NEWTON_LIMIT = .01
ANOVA, REML = 'ANOVA', 'REML'
CLASSICAL, HENDERSON1, HENDERSON3 = 'classical', 'henderson1', 'henderson3'


class GTheoryError(ValueError):
    """A result that is undefined, unidentifiable or outside the supported range."""


def _d(facets, parents=None, replicated=False):
    return dict(facets=list(facets), parents={k: list(v) for k, v in (parents or {}).items()}, replicated=replicated)


# child: parents. Designs in which persons are nested in every other facet need replication:
# otherwise the person effect cannot be separated from residual error.
DESIGNS = {
    'p x i': _d('pi'), 'p x r': _d('pr'), 'i:p': _d('pi', {'i': 'p'}),
    'p x i x r': _d('pir'), 'p x (r:i)': _d('pir', {'r': 'i'}), 'p x (i:r)': _d('pir', {'i': 'r'}),
    '(r:p) x i': _d('pir', {'r': 'p'}), '(i:p) x r': _d('pir', {'i': 'p'}), 'r:(p x i)': _d('pir', {'r': 'pi'}),
    'r:i:p': _d('pir', {'i': 'p', 'r': 'i'}), 'i:r:p': _d('pir', {'r': 'p', 'i': 'r'}),
    '(p:i) x r': _d('pir', {'p': 'i'}), '(p:r) x i': _d('pir', {'p': 'r'}),
    'p:i:r': _d('pir', {'p': 'i', 'i': 'r'}, True), 'p:r:i': _d('pir', {'p': 'r', 'r': 'i'}, True),
    'p:(i x r)': _d('pir', {'p': 'ir'}, True),
    'p x i x r x o': _d('piro'), 'p x (r:i) x o': _d('piro', {'r': 'i'}), 'p x (i:r) x o': _d('piro', {'i': 'r'}),
    'p x (r:(i x o))': _d('piro', {'r': 'io'}), 'p x (r:i:o)': _d('piro', {'r': 'i', 'i': 'o'}),
}


# ------------------------------------------------------------------ design algebra
def notation(facets, parents):
    """Brennan's notation: primary facets, a colon, then the facets they are nested in."""
    closure = {}

    def up(f):
        if f not in closure:
            closure[f] = {f}.union(*[up(q) for q in parents.get(f, [])])
        return closure[f]
    members = set(facets)
    order = {f: n for n, f in enumerate(facets)}

    def label(group):
        nested_in = {g for f in group for g in up(f) if g != f}
        primary = sorted(group - nested_in, key=order.get)
        return ''.join(primary) + (':' + label(nested_in) if nested_in else '')
    return label(members)


def design_plan(design, fixed=(), replicated=None):
    """Facets, effects and labels of a design key or of an explicit specification."""
    return _design_plan(design, fixed, replicated)


def _design_plan(design, fixed=(), replicated=None):
    if isinstance(design, str):
        if design not in DESIGNS:
            raise GTheoryError('Tanımsız ölçme deseni.')
        spec = {k: v for k, v in DESIGNS[design].items()}
    else:
        spec = {k: v for k, v in dict(design).items() if k != 'fixed'}
        fixed = tuple(fixed) or tuple(design.get('fixed', ()))
    if replicated is not None:
        spec['replicated'] = bool(replicated)
    spec['fixed'] = sorted(fixed)
    try:
        plan = specification(spec)
    except ValueError as exc:
        raise GTheoryError({
            'Fixed facets require fixed ancestors':
                'Sabit bir yüzey, rastgele bir yüzeyin içinde yuvalanamaz; önce üst yüzeyi sabit tanımlayın.',
            'Cyclic nesting': 'Yuvalanma ilişkisi döngüsel olamaz.',
        }.get(str(exc), 'Desen tanımı geçersiz: birey (p) ile bir–dört ayrı yüzey gerekir.')) from exc
    parents = plan['parents']
    facets = plan['facets']
    rank = lambda t: (len(t.split(':')), [facets.index(f) for f in t.split(':')])
    plan['random_terms'], plan['fixed_terms'] = sorted(plan['random_terms'], key=rank), sorted(plan['fixed_terms'], key=rank)
    names = lambda key: tuple(f for f in facets if f in key.split(':'))
    labels = {t: notation(names(t), parents) for t in plan['random_terms'] + plan['fixed_terms']}
    full = notation(facets, parents)
    labels[plan['residual']] = 'e' if plan['replicated'] else full + ',e'
    plan.update(labels=labels, name=design if isinstance(design, str) else full,
                components=plan['random_terms'] + [plan['residual']],
                strata=[f for f in plan['closure']['p'] if f != 'p'])
    return plan


def _facets(plan, term):
    return set(plan['source_facets'].get(term, term.split(':')))


def error_structure(plan, scope='within'):
    """Which components enter universe-score, relative and absolute error variance.

    ``within``: persons are compared inside the stratum they are nested in.
    ``across``: strata (for example classes) are attributes of the person, so their variance
    belongs to the universe score.
    """
    return _error_structure(plan, scope)


def _error_structure(plan, scope='within'):
    person, fixed = set(plan['closure']['p']), set(plan['fixed'])
    if scope not in ('within', 'across'):
        raise GTheoryError('Karşılaştırma kapsamı geçersiz.')
    if scope == 'across' and not plan['strata']:
        raise GTheoryError('Bireyler bir yüzeyin içinde yuvalanmadıkça katmanlar arası karşılaştırma tanımlı değildir.')
    if scope == 'across' and set(plan['strata']) & fixed:
        raise GTheoryError('Katman yüzeyi sabitken katmanlar arası evren puanı varyansı tanımlı değildir.')
    if not plan['replicated'] and _facets(plan, plan['residual']) <= person | fixed:
        raise GTheoryError(
            'Evren puanı varyansı hatadan ayrılamıyor: tekrar ölçümü yok ve genellenecek rastgele yüzey bulunmuyor. '
            'En az bir rastgele yüzey tanımlayın veya hücre başına birden çok gözlem kullanın.')
    role = {}
    for term in plan['components']:
        members = _facets(plan, term)
        random_error = members - person - fixed
        if term == plan['residual'] or random_error:
            relative = 'p' in members or (scope == 'across' and bool(members & person))
            role[term] = 'relative' if relative else 'absolute'
        elif 'p' in members or scope == 'across':
            role[term] = 'universe'
        else:
            role[term] = 'stratum'
    return role


def _divisor(plan, term, sizes):
    person = set(plan['closure']['p'])
    return float(np.prod([sizes[f] for f in _facets(plan, term) - person]))


# ------------------------------------------------------------------ data
def _codes(frame, members):
    code = np.zeros(len(frame), np.int64)
    for f in members:
        values = frame[f].to_numpy()
        code = pd.factorize(code * (int(values.max()) + 1) + values, sort=False)[0]
    return code


def prepare(data, plan, columns, score):
    """Integer facet codes and centred, scaled scores. Rows without a score are missing cells."""
    facets = plan['facets']
    if set(columns) != set(facets):
        raise GTheoryError('Her yüzey için bir sütun seçin.')
    chosen = [columns[f] for f in facets] + [score]
    if len(set(chosen)) != len(chosen):
        raise GTheoryError('Aynı sütun iki rolde kullanılamaz.')
    if not data.columns.is_unique or set(chosen) - set(data.columns):
        raise GTheoryError('Seçilen sütunlar veri kümesinde bulunamadı.')
    raw = data.loc[:, chosen].set_axis(facets + ['score'], axis=1)
    if len(raw) > MAX_ROWS:
        raise GTheoryError('En çok 200000 satır çözümlenebilir.')
    if raw[facets].isna().any().any():
        raise GTheoryError('Yüzey sütunlarında boş kimlik var; önce veriyi düzeltin.')
    values = pd.to_numeric(raw.score, errors='coerce')
    if (values.isna() & raw.score.notna()).any() or np.isinf(values).any():
        raise GTheoryError('Puan sütunu sonlu sayılardan oluşmalıdır.')
    missing = int(values.isna().sum())
    raw = raw.assign(score=values)[values.notna()].reset_index(drop=True)
    if len(raw) < 4 or raw.score.nunique() < 2:
        raise GTheoryError('Puanlar değişkenlik göstermiyor veya gözlem sayısı yetersiz.')
    frame, labels = pd.DataFrame(index=raw.index), {}
    for f in facets:
        frame[f], levels = pd.factorize(raw[f], sort=False)
        labels[f] = [str(x) for x in levels]
        if len(set(labels[f])) != len(levels):
            raise GTheoryError('Aynı metne dönüşen farklı düzey kimlikleri var.')
        if len(levels) < 2:
            raise GTheoryError(f'{f} yüzeyinde en az iki düzey gereklidir.')
    # A nested level is identified inside its parents, so labels may repeat between parents.
    notes = []
    for f in facets:
        above = [g for g in plan['closure'][f] if g != f]
        if above and _codes(frame, [f, *above]).max() + 1 > frame[f].nunique():
            notes.append(dict(facet=f, parents=above))
        for g in facets:
            if g != f and g not in above and f not in plan['closure'][g] and frame.groupby(f)[g].nunique().max() == 1:
                raise GTheoryError(f'Veride her {f} düzeyi tek bir {g} düzeyinde görülüyor: {f}, {g} içinde yuvalanmıştır. '
                                   'Bu ilişkiyi içeren bir desen seçin.')
    cells = {t: _codes(frame, [f for f in facets if f in _facets(plan, t)])
             for t in plan['random_terms'] + plan['fixed_terms']}
    full = _codes(frame, facets)
    size = np.bincount(full)
    if not plan['replicated'] and size.max() > 1:
        raise GTheoryError('Aynı hücrede birden çok gözlem var. Veri tekrar ölçümü içeriyorsa bunu belirtin; '
                           'değilse yinelenen satırları düzeltin.')
    if plan['replicated'] and size.max() < 2:
        raise GTheoryError('Tekrar ölçümü seçildi ancak hiçbir hücrede birden çok gözlem yok.')
    # Levels per person (inside the parents of the facet): the sample size a person actually receives.
    person = set(plan['closure']['p'])
    sizes, levels, equal = {}, {}, True
    for f in facets:
        parents = [g for g in facets if g in plan['closure'][f] and g != f]
        group = [g for g in facets if g in (person | set(parents)) and g != f] if f not in person else parents
        whole = pd.Series(_codes(frame, [f, *parents]))
        key = _codes(frame, group) if group else np.zeros(len(frame), np.int64)
        count = whole.groupby(key).nunique().to_numpy()
        # Persons and their strata are counted across the data set; other facets per person.
        sizes[f] = float(len(count) / np.sum(1. / count))
        levels[f] = int(whole.nunique())
        within = whole.groupby(_codes(frame, parents) if parents else np.zeros(len(frame), np.int64)).nunique()
        equal &= within.nunique() == 1
        if within.max() < 2:
            raise GTheoryError(f'{f} yüzeyinin her üst düzeyinde tek düzey var; bu yüzeyin etkisi ayrıştırılamaz.')
    if plan['replicated']:
        sizes['rep'] = float(len(size) / np.sum(1. / size))
    expected = np.prod([sizes[f] for f in facets])
    balanced = bool(equal and len(set(size)) == 1 and round(expected) == len(size)
                    and all(abs(sizes[f] - round(sizes[f])) < 1e-12 for f in facets))
    centre, scale = float(raw.score.mean()), float(raw.score.std(ddof=0))
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(centre):
        raise GTheoryError('Puan ölçeği sayısal hesaplama aralığının dışında.')
    y = (raw.score.to_numpy(float) - centre) / scale
    return dict(frame=frame, y=y, cells=cells, full=full, centre=centre, scale=scale, sizes=sizes, levels=levels,
                balanced=balanced, missing=missing, notes=notes, labels=labels, observations=len(raw))


def _check_aliases(prep, plan):
    """Effects that partition the observations identically cannot be separated by any estimator."""
    seen = {}
    residual = plan['labels'][plan['residual']]
    for term in plan['fixed_terms'] + plan['random_terms']:
        code = prep['cells'][term]
        if code.max() + 1 == prep['observations']:
            raise GTheoryError(f'{plan["labels"][term]} etkisi artık varyansla ({residual}) tamamen karışıktır; '
                               'bu verilerle ayrı kestirilemez.')
        key = code.tobytes()
        if key in seen:
            raise GTheoryError(f'{plan["labels"][seen[key]]} ve {plan["labels"][term]} etkileri bu verilerde birbirinden '
                               'ayrılamıyor. Yuvalanma tanımını ve eksik hücreleri denetleyin.')
        seen[key] = term


# ------------------------------------------------------------------ method of moments
def _lattice(plan):
    rank = lambda t: (len(t.split(':')), [plan['facets'].index(f) for f in t.split(':')])
    return sorted(plan['fixed_terms'] + plan['random_terms'], key=rank)


def _total_sums(prep, plan):
    """Uncorrected-for-order (Henderson I / analogous ANOVA) sums of squares from cell totals."""
    y, n = prep['y'], len(prep['y'])
    terms = _lattice(plan)
    random = plan['random_terms']
    total = {t: np.bincount(prep['cells'][t]) for t in terms}
    squares, traces, cells = {}, {}, {}
    for t in terms:
        code = prep['cells'][t]
        squares[t] = float(np.sum(np.bincount(code, weights=y) ** 2 / total[t]))
        cells[t] = len(total[t])
        row = []
        for b in random:
            pair = pd.factorize(code * (int(prep['cells'][b].max()) + 1) + prep['cells'][b])[0]
            count = np.bincount(pair)
            owner = np.zeros(len(count), np.int64)
            owner[pair] = code
            row.append(float(np.sum(count.astype(float) ** 2 / total[t][owner])))
        traces[t] = np.array(row)
    mean = np.array([float(np.sum(np.bincount(prep['cells'][b]).astype(float) ** 2)) / n for b in random])
    ss, df, k, sets = {}, {}, {}, {t: _facets(plan, t) for t in terms}
    combos = {}
    for t in terms:
        below = [b for b in terms if sets[b] < sets[t]]
        ss[t] = squares[t] - sum(ss[b] for b in below)
        df[t] = cells[t] - 1 - sum(df[b] for b in below)
        k[t] = traces[t] - mean - sum((k[b] for b in below), np.zeros(len(random)))
        combos[t] = {t: 1.}
        for b in below:
            for name, c in combos[b].items():
                combos[t][name] = combos[t].get(name, 0.) - c
    grand = float(y @ y)
    ss['_e'] = grand - sum(ss[t] for t in terms)
    df['_e'] = n - 1 - sum(df[t] for t in terms)
    k['_e'] = np.full(len(random), float(n)) - mean - sum((k[t] for t in terms), np.zeros(len(random)))
    return terms, ss, df, k, combos


def _sequential_sums(prep, plan):
    """Henderson III: reductions in sum of squares from fitting terms in hierarchical order."""
    y, n = prep['y'], len(prep['y'])
    terms = plan['fixed_terms'] + [t for t in _lattice(plan) if t in plan['random_terms']]
    random = plan['random_terms']
    width = sum(int(prep['cells'][t].max()) + 1 for t in terms)
    if width > MAX_COLUMNS or width * n > MAX_CELLS:
        raise GTheoryError('Ardışık ANOVA (Henderson III) bu büyüklükteki dengesiz veri için bellek sınırını aşıyor. '
                           'Henderson I veya REML seçin.')
    incidence = {t: sparse.csr_matrix((np.ones(n), (np.arange(n), prep['cells'][t]))) for t in terms}
    basis = np.full((n, 1), 1. / np.sqrt(n))
    ss, df, k, pieces = {}, {}, {}, {}
    for t in terms:
        block = incidence[t].toarray()
        block -= basis @ (incidence[t].T @ basis).T
        block -= basis @ (basis.T @ block)
        q, r, _ = linalg.qr(block, mode='economic', pivoting=True)
        diagonal = np.abs(np.diag(r))
        rank = int(np.sum(diagonal > 1e-9 * np.sqrt(n)))
        q = q[:, :rank]
        q -= basis @ (basis.T @ q)
        if rank:
            q = linalg.qr(q, mode='economic')[0]
        ss[t], df[t] = float(np.sum((q.T @ y) ** 2)), rank
        k[t] = np.array([float(np.sum((incidence[b].T @ q) ** 2)) for b in random])
        pieces[t] = q
        basis = np.hstack((basis, q))
    ss['_e'] = float(y @ y) - sum(ss[t] for t in terms)
    df['_e'] = n - 1 - sum(df[t] for t in terms)
    k['_e'] = np.zeros(len(random))
    return terms, ss, df, k, (incidence, pieces)


def _moment_covariance_i(prep, plan, terms, combos, variance):
    """Normal-theory covariance of Henderson I sums of squares at the given components."""
    n = len(prep['y'])
    if n > 3000:
        return None
    random = plan['random_terms']
    codes = {**{t: prep['cells'][t] for t in terms}, '_y': np.arange(n)}
    z = {t: sparse.csr_matrix((np.ones(n), (np.arange(n), c))) for t, c in codes.items()}
    z['_m'] = sparse.csr_matrix(np.ones((n, 1)))
    names = ['_m', *terms, '_y']
    half = {t: z[t] @ sparse.diags(1. / np.sqrt(np.asarray(z[t].sum(0)).ravel())) for t in names}
    gram = np.zeros((len(names), len(names)))
    applied = {}
    for t in names:
        v = variance['_e'] * half[t]
        for b in random:
            if variance[b]:
                v = v + variance[b] * (z[b] @ (z[b].T @ half[t]))
        applied[t] = v
    for a, s in enumerate(names):
        for b in range(a, len(names)):
            gram[a, b] = gram[b, a] = 2 * (half[s].T @ applied[names[b]]).power(2).sum()
    # rows: each SS as a combination of uncorrected squares
    rows = []
    for t in terms:
        row = np.zeros(len(names))
        for name, c in combos[t].items():
            row[names.index(name)] += c
        row[0] -= sum(combos[t].values())
        rows.append(row)
    last = np.zeros(len(names))
    last[-1], last[0] = 1., -1.
    rows.append(last - sum(rows))
    rows = np.array(rows)
    return rows @ gram @ rows.T


def _moment_covariance_iii(plan, terms, extra, df, variance):
    incidence, pieces = extra
    q = np.hstack([pieces[t] for t in terms])
    v = variance['_e'] * np.eye(q.shape[1])
    for b in plan['random_terms']:
        if variance[b]:
            m = incidence[b].T @ q
            v += variance[b] * (m.T @ m)
    edges = np.cumsum([0] + [pieces[t].shape[1] for t in terms])
    size = len(terms) + 1
    out = np.zeros((size, size))
    for a in range(size - 1):
        for b in range(size - 1):
            out[a, b] = 2 * np.sum(v[edges[a]:edges[a + 1], edges[b]:edges[b + 1]] ** 2)
    out[-1, -1] = 2 * variance['_e'] ** 2 * df['_e']
    return out


def _satterthwaite(estimate, variance, level):
    if not (estimate > 0 and variance > 0):
        return np.nan, np.nan, np.nan
    nu, tail = 2 * estimate ** 2 / variance, (1 - level) / 2
    low = stats.chi2.ppf(tail, nu)
    if low < 1e-8:                       # too few effective degrees of freedom for a usable upper limit
        return nu, np.nan, np.nan
    return nu, nu * estimate / stats.chi2.ppf(1 - tail, nu), nu * estimate / low


def _moments(prep, plan, method, level):
    """ANOVA table, expected mean squares and method-of-moments components."""
    if not prep['balanced'] and method == HENDERSON1 and plan['fixed']:
        raise GTheoryError('Henderson I yalnız rastgele yüzeyli modeller içindir. Sabit yüzeyli dengesiz veride '
                           'Henderson III veya REML seçin.')
    sequential = not prep['balanced'] and method == HENDERSON3
    terms, ss, df, k, extra = (_sequential_sums if sequential else _total_sums)(prep, plan)
    random = plan['random_terms']
    rows = random + ['_e']
    system = np.array([[*k[t], df[t]] for t in rows], float)
    right = np.array([ss[t] for t in rows])
    if min(df[t] for t in rows) <= 0:
        bad = [plan['labels'][plan['residual'] if t == '_e' else t] for t in rows if df[t] <= 0]
        raise GTheoryError('Serbestlik derecesi kalmadığı için şu etkiler ANOVA ile kestirilemez: ' + ', '.join(bad) + '.')
    norm = np.abs(system).max(1, keepdims=True)
    column = np.abs(system / norm).max(0)
    if np.linalg.cond(system / norm / column) > CONDITION_LIMIT:
        raise GTheoryError('Beklenen kareler ortalaması denklemleri tekil: varyans bileşenleri bu verilerle ayrıştırılamaz.')
    inverse = np.linalg.inv(system / norm / column) / column[:, None] / norm.T
    estimate = inverse @ right
    scale = prep['scale'] ** 2
    plug = {t: max(float(v), 0.) for t, v in zip(rows, estimate)}
    if prep['balanced']:
        mean_square = right / np.array([df[t] for t in rows])
        degrees = np.array([df[t] for t in rows], float)
        spread = np.diag(2 * right ** 2 / (degrees + 2))                 # unbiased variance estimate (Brennan, 2001)
        naive = np.diag(2 * right ** 2 / degrees)                        # Satterthwaite degrees of freedom
    elif sequential:
        mean_square = right / np.array([df[t] for t in rows])
        order = terms + ['_e']
        pick = [order.index(t) for t in rows]
        spread = naive = _moment_covariance_iii(plan, terms, extra, df, plug)[np.ix_(pick, pick)]
    else:
        mean_square = right / np.array([df[t] for t in rows])
        spread = naive = _moment_covariance_i(prep, plan, terms, extra, plug)
        if spread is not None:
            pick = [(terms + ['_e']).index(t) for t in rows]
            spread = naive = spread[np.ix_(pick, pick)]
    covariance = None if spread is None else inverse @ spread @ inverse.T * scale ** 2
    flat = None if naive is None else inverse @ naive @ inverse.T * scale ** 2
    names = [plan['residual'] if t == '_e' else t for t in rows]
    raw = estimate * scale
    table = pd.DataFrame(dict(raw=raw, used=np.maximum(raw, 0.)), index=names)
    if covariance is not None:
        table['se'] = np.sqrt(np.diag(covariance))
        exact = prep['balanced'] or sequential
        interval = [_satterthwaite(raw[j], flat[j, j], level) for j in range(len(rows))]
        table['df_approx'], table['lower'], table['upper'] = map(np.array, zip(*interval))
        if exact:
            tail, nu = (1 - level) / 2, df['_e']
            residual = ss['_e'] * scale
            table.loc[names[-1], ['df_approx', 'lower', 'upper']] = [
                nu, residual / stats.chi2.ppf(1 - tail, nu), residual / stats.chi2.ppf(tail, nu)]
        table['interval'] = ['satterthwaite'] * (len(rows) - 1) + ['exact' if exact else 'satterthwaite']
    order = _lattice(plan) if not sequential else terms
    display = order + ['_e']
    label = lambda t: plan['labels'][plan['residual'] if t == '_e' else t]
    anova = pd.DataFrame([dict(source=label(t), df=int(df[t]), ss=ss[t] * scale,
                               ms=ss[t] * scale / df[t] if df[t] > 0 else np.nan) for t in display],
                         index=[plan['residual'] if t == '_e' else t for t in display])
    coefficients = pd.DataFrame([[*(k[t] / df[t]), 1.] if df[t] > 0 else [np.nan] * len(rows) for t in display],
                                index=anova.index, columns=names)
    coefficients = coefficients.mask(np.abs(coefficients) < 1e-10, 0.)
    anova['ems'] = [_ems_text(plan, t, coefficients.loc[t]) for t in anova.index]
    anova.loc['total'] = ['Toplam', int(prep['observations'] - 1), float(prep['y'] @ prep['y']) * scale, np.nan, '']
    anova['df'] = anova['df'].astype(int)
    return dict(table=table, anova=anova, ems=coefficients, covariance=None if covariance is None else
                pd.DataFrame(covariance, index=names, columns=names),
                method=CLASSICAL if prep['balanced'] else method, mean_square=pd.Series(mean_square * scale, index=names))


def _ems_text(plan, term, row):
    """Residual first, then interactions down to the effect itself, as in published EMS tables."""
    parts = []
    labels = plan['labels']
    number = lambda v: str(int(round(v))) if abs(v - round(v)) < 1e-6 else f'{v:.3f}'
    for name in sorted(row.index, key=lambda t: (t != plan['residual'], -len(t.split(':')), t)):
        value = float(row[name])
        if np.isfinite(value) and abs(value) > 1e-9:
            coefficient = '' if abs(value - 1) < 1e-9 else number(abs(value))
            parts.append(('− ' if value < 0 else '+ ' if parts else '') + f'{coefficient}σ²({labels[name]})')
    if term in plan['fixed_terms']:
        parts.append(f'+ φ({labels[term]})')
    return ' '.join(parts)


# ------------------------------------------------------------------ REML
def _restricted_state(prep, plan, variance):
    """Restricted score, observed and expected information at given components (scaled scores)."""
    n, random = len(prep['y']), plan['random_terms']
    blocks = [sparse.csr_matrix((np.ones(n), (np.arange(n), prep['cells'][t]))) for t in random]
    z = sparse.hstack(blocks).tocsr()
    q = z.shape[1]
    if q > MAX_COLUMNS:
        return None
    x = np.hstack([np.ones((n, 1))] + [
        np.eye(int(prep['cells'][t].max()) + 1)[prep['cells'][t]] for t in plan['fixed_terms']])
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    x = u[:, s > 1e-10 * s[0]]
    y, rank = prep['y'], x.shape[1]
    error = variance[-1]
    ztz = (z.T @ z).toarray()
    edges = np.cumsum([0] + [b.shape[1] for b in blocks])
    weight = np.concatenate([np.full(b.shape[1], v) for b, v in zip(blocks, variance)]) / error
    root = np.sqrt(weight)
    inner = np.eye(q) + root[:, None] * ztz * root
    factor = linalg.cho_factor(inner)
    solve = lambda m: m - (z @ (root[:, None] * linalg.cho_solve(factor, root[:, None] * (z.T @ m))) if m.ndim == 2
                           else z @ (root * linalg.cho_solve(factor, root * (z.T @ m))))
    vx = solve(x) / error
    xvx = x.T @ vx
    lower = linalg.cho_factor(xvx)
    beta = linalg.cho_solve(lower, vx.T @ y)
    py = solve(y - x @ beta) / error
    # Z'V^-1 Z and Z'PZ through the random-effect dimension only
    left = root[:, None] * ztz
    zvz = (ztz - left.T @ linalg.cho_solve(factor, left)) / error
    zvx = z.T @ vx
    zpz = zvz - zvx @ linalg.cho_solve(lower, zvx.T)
    m = len(random) + 1
    zpy = z.T @ py
    part = lambda j: slice(edges[j], edges[j + 1])
    trace = np.array([np.trace(zpz[part(j), part(j)]) for j in range(m - 1)] + [0.])
    trace[-1] = (n - rank - variance[:-1] @ trace[:-1]) / error
    cross = np.zeros((m, m))
    for a in range(m - 1):
        for b in range(m - 1):
            cross[a, b] = np.sum(zpz[part(a), part(b)] ** 2)
    for a in range(m - 1):
        cross[a, -1] = cross[-1, a] = (trace[a] - variance[:-1] @ cross[a, :-1]) / error
    cross[-1, -1] = (trace[-1] - variance[:-1] @ cross[-1, :-1]) / error
    quadratic = np.array([np.sum(zpy[part(j)] ** 2) for j in range(m - 1)] + [py @ py])
    # y'P K_a P K_b P y for the observed information
    ppy = [z @ np.concatenate([zpy[part(j)] if i == j else np.zeros(edges[i + 1] - edges[i])
                               for i in range(m - 1)]) for j in range(m - 1)] + [py]
    project = lambda v: (lambda w: w - vx @ linalg.cho_solve(lower, x.T @ w))(solve(v) / error)
    second = np.array([[a @ project(b) for b in ppy] for a in ppy])
    expected = cross / 2
    one = np.ones(n)
    ones = solve(one) / error
    determinant = lambda f: 2 * np.log(np.abs(np.diag(f[0]))).sum()
    # Up to a constant that depends only on the parametrisation of the fixed effects
    loglik = -(n * np.log(error) + determinant(factor) + determinant(lower) + (y - x @ beta) @ py + (n - rank) * np.log(2 * np.pi)) / 2
    return dict(score=(quadratic - trace) / 2, expected=expected, observed=second - expected, rank=rank, loglik=float(loglik),
                intercept=float(ones @ y / (one @ ones)), intercept_variance=float(1 / (one @ ones)))


def _optimum(state, values):
    """Distance from the restricted maximum in standard errors, zero components that should be positive, and curvature."""
    free, score, expected = values > 0, state['score'], state['expected']
    information = expected[np.ix_(free, free)]
    eigen = np.linalg.eigvalsh(information / np.sqrt(np.outer(np.diag(information), np.diag(information))))
    if eigen[0] <= 0 or eigen[-1] / eigen[0] > CONDITION_LIMIT:
        raise GTheoryError('Varyans bileşenleri bu verilerle tekil bilgi matrisi veriyor; REML sonuçları tanımlanamaz.')
    decrement = float(np.sqrt(max(score[free] @ np.linalg.solve(information, score[free]), 0.)))
    blocked = ~free & (score > NEWTON_LIMIT * np.sqrt(np.diag(expected)))
    curvature = bool(np.linalg.eigvalsh(state['observed'][np.ix_(free, free)]).min() > 0)
    return decrement, blocked, curvature


def _finish(prep, plan, values):
    """Fisher scoring on the same restricted likelihood, for a fit that the lme4 optimizer left short of the maximum."""
    state, steps = _restricted_state(prep, plan, values), 0
    while steps < 50:
        decrement, blocked, _ = _optimum(state, values)
        if decrement <= NEWTON_LIMIT / 100 and not blocked.any():
            break
        free = (values > 0) | blocked
        move = np.zeros(len(values))
        move[free] = np.linalg.solve(state['expected'][np.ix_(free, free)], state['score'][free])
        for half in range(30):
            trial = np.maximum(values + move * .5 ** half, 0.)
            if trial[-1] > 0:
                ahead = _restricted_state(prep, plan, trial)
                if ahead['loglik'] > state['loglik']:
                    break
        else:
            break
        values, state, steps = trial, ahead, steps + 1
    return values, state, steps


def _reml(prep, plan, level, profile):
    rscript = shutil.which('Rscript')
    if not rscript:
        raise GTheoryError('REML çalıştırılamadı: sunucuda R bulunamadı. Başka bir kestirici onun yerine kullanılmadı.')
    bridge = {k: plan[k] for k in ('facets', 'random_terms', 'fixed_terms', 'residual')}
    with tempfile.TemporaryDirectory(prefix='gtheory-') as tmp:
        folder = Path(tmp)
        frame = prep['frame'].copy()
        for f in plan['facets']:            # nested levels are identified inside their parents
            frame[f] = _codes(prep['frame'], [g for g in plan['facets'] if g in plan['closure'][f]])
        frame.assign(score=prep['y']).to_csv(folder / 'data.csv', index=False)
        try:
            run = subprocess.run([rscript, str(ROOT / 'scripts/gtheory_reml.R'), str(folder / 'data.csv'),
                                  'json:' + json.dumps(bridge), str(folder), 'profile' if profile else 'none', repr(float(level))],
                                 capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise GTheoryError('REML kestirimi 180 saniyede tamamlanmadı.') from exc
        if run.returncode:
            reason = (run.stderr or run.stdout).strip().splitlines()
            raise GTheoryError('REML kestirimi başarısız oldu: ' + ' '.join(reason[-3:])[-400:])
        info = json.loads((folder / 'diagnostics.json').read_text())
        variance = pd.read_csv(folder / 'variance.csv').set_index('source').Variance.reindex(plan['components'])
        limits = pd.read_csv(folder / 'profile_ci.csv')
    values = variance.to_numpy(float)
    if not np.isfinite(values).all() or values.min() < 0 or values[-1] <= 0:
        raise GTheoryError('REML geçerli varyans bileşeni üretmedi.')
    # Preserve the likelihood offset of lme4's original fixed-effect coding.
    original = _restricted_state(prep, plan, values) if ((values > 0) & (values < 1e-10)).any() else None
    values = np.where(values < 1e-10, 0., values)
    state = _restricted_state(prep, plan, values)
    first = (original or state or {}).get('loglik')
    if state is not None:                   # a numerically zero component with a negative score lies on the boundary
        tiny = (values > 0) & (values < 1e-6) & (state['score'] < 0)
        if tiny.any():
            values = np.where(tiny, 0., values)
            state = _restricted_state(prep, plan, values)
    steps = 0
    if state is not None:
        decrement, blocked, curvature = _optimum(state, values)
        if decrement > NEWTON_LIMIT or blocked.any() or not curvature:
            values, state, steps = _finish(prep, plan, values)
            decrement, blocked, curvature = _optimum(state, values)
        info['logLik'] += state['loglik'] - first
    zero = values == 0
    scale = prep['scale'] ** 2
    table = pd.DataFrame(dict(raw=values * scale, used=values * scale), index=plan['components'])
    check = dict(verified=False, newton_decrement=None, scoring_steps=steps,
                 boundary=[plan['labels'][t] for t, z in zip(table.index, zero) if z])
    if state is not None:
        free = ~zero
        information = state['expected'][np.ix_(free, free)]
        check.update(verified=decrement <= NEWTON_LIMIT and not blocked.any() and curvature, newton_decrement=decrement, curvature=curvature)
        if not check['verified']:
            raise GTheoryError('REML çözümü bağımsız optimumluk denetimini geçmedi; bileşenler ve katsayılar sunulmadı.')
        covariance = np.full((len(values),) * 2, np.nan)
        covariance[np.ix_(free, free)] = np.linalg.inv(information) * scale ** 2
        table['se'] = np.sqrt(np.diag(covariance))
        covariance = pd.DataFrame(np.nan_to_num(covariance), index=table.index, columns=table.index)
        mean = prep['centre'] + prep['scale'] * state['intercept'], scale * state['intercept_variance']
    elif not info['converged'] or info['singular']:  # too large for the independent check
        raise GTheoryError('REML çözümü yakınsama ölçütünü karşılamadı; bu büyüklükte bağımsız denetim yapılamadı.')
    else:
        covariance, mean = None, None
    profile_table, profile_status = None, 'off'
    if profile:
        profile_status = info.get('profile_status', 'ML_gate')
        if not info['converged'] or info['singular'] or not info['hessian_pd'] or zero.any():
            profile_status = 'REML_gate'
        elif steps or not np.array_equal(values, variance.to_numpy(float)):
            profile_status = 'refined'
        elif profile_status == 'ML':
            profile_table = _checked_profile(info, limits, plan, level, scale)
            if profile_table is None:
                profile_status = 'ML_gate'
    shift = -(prep['observations'] - (state or info).get('rank', info['fixed_rank'])) * np.log(prep['scale'])
    diagnostics = dict(converged=True, r_converged=info['converged'], r_singular=info['singular'], optimizer_messages=[str(m) for m in info.get('messages') or []], **check,
                       loglik=info['logLik'] + shift, mean=None if plan['fixed_terms'] or mean is None else mean[0],
                       mean_variance=None if plan['fixed_terms'] or mean is None else mean[1],
                       formula=info['formula'], versions={k: v for k, v in info['versions'].items() if isinstance(v, str)})
    diagnostics.update(profile_requested=float(level) if profile else None, profile_status=profile_status,
                       profile_level=info.get('profile_level') if profile_table is not None else None)
    return dict(table=table, covariance=covariance, diagnostics=diagnostics, ml_profile=profile_table)


def _checked_profile(info, limits, plan, level, scale):
    # Verify the actual level, component identities and ML centres before displaying any limits.
    terms = plan['components']
    centres = info.get('profile_variance', {})
    if (info.get('profile_level') != level or set(centres) != set(terms) or
            len(limits) != len(terms) or set(limits.source) != set(terms)):
        return None
    out = limits.set_index('source').loc[terms, ['lower', 'upper']].copy()
    out.insert(0, 'ml', pd.Series(centres))
    out *= scale
    if (not np.isfinite(out.to_numpy()).all() or (out.lower < 0).any() or (out.ml <= 0).any()
            or (out.lower > out.ml).any() or (out.ml > out.upper).any()):
        return None
    out.insert(0, 'source', [plan['labels'][t] for t in terms])
    return out


# ------------------------------------------------------------------ coefficients
def coefficients(components, plan, sizes, scope='within'):
    """Universe-score, relative and absolute error variances and both coefficients of one D design."""
    role = error_structure(plan, scope)
    needed = {f for t in role for f in _facets(plan, t)} - set(plan['closure']['p'])
    if needed - set(sizes):
        raise GTheoryError('Her yüzey için karar çalışması büyüklüğü gerekir.')
    for f in needed:
        _count(sizes[f])
    share = {t: float(components[t]) / _divisor(plan, t, sizes) for t in role}
    if any(not np.isfinite(v) or v < 0 for v in share.values()):
        raise GTheoryError('Varyans bileşenleri negatif veya geçersiz.')
    universe = sum(v for t, v in share.items() if role[t] == 'universe')
    relative = sum(v for t, v in share.items() if role[t] == 'relative')
    absolute = relative + sum(v for t, v in share.items() if role[t] == 'absolute')
    if universe <= 0:
        raise GTheoryError('Evren puanı varyansı sıfır kestirildi; güvenirlik katsayıları tanımsızdır.')
    return dict(universe=universe, relative_error=relative, absolute_error=absolute, relative_sem=float(np.sqrt(relative)),
                absolute_sem=float(np.sqrt(absolute)), g=universe / (universe + relative), phi=universe / (universe + absolute))


def _gradient(plan, sizes, scope, values):
    """Derivatives of G and Phi with respect to every component."""
    role = error_structure(plan, scope)
    u, r, a = values['universe'], values['relative_error'], values['absolute_error']
    g, phi = [], []
    for t in plan['components']:
        w = 1. / _divisor(plan, t, sizes)
        kind = role[t]
        g.append(w * r / (u + r) ** 2 if kind == 'universe' else -w * u / (u + r) ** 2 if kind == 'relative' else 0.)
        phi.append(w * a / (u + a) ** 2 if kind == 'universe' else 0. if kind == 'stratum' else -w * u / (u + a) ** 2)
    return np.array(g), np.array(phi)


def _check_level(level):
    if not isinstance(level, (int, float, np.floating)) or not .5 < level < 1:
        raise GTheoryError('Güven düzeyi 0.50 ile 1 arasında olmalıdır.')


def exact_g_interval(moments, plan, sizes, scope='within', level=.95):
    """F-based interval for the generalizability coefficient, or None.

    Exact under normality when E(MS_1) = E(MS_2) + c * universe variance and the relative error variance is
    d * E(MS_2): the ratio of the two mean squares then determines the coefficient.
    """
    _check_level(level)
    if moments['method'] != CLASSICAL:
        return None
    role = error_structure(plan, scope)
    names, ems = plan['components'], moments['ems'].loc[plan['components']]
    universe = np.array([1. / _divisor(plan, t, sizes) if role[t] == 'universe' else 0. for t in names])
    relative = np.array([1. / _divisor(plan, t, sizes) if role[t] == 'relative' else 0. for t in names])

    def ratio(vector, basis):
        c = float(vector @ basis / (basis @ basis))
        return c if c > 0 and np.allclose(vector, c * basis, rtol=0, atol=1e-10 * np.abs(vector).max()) else None
    for low in names:
        d = ratio(relative, ems.loc[low].to_numpy(float))
        if d is None:
            continue
        for high in names:
            c = ratio(ems.loc[high].to_numpy(float) - ems.loc[low].to_numpy(float), universe) if high != low else None
            if c is None:
                continue
            f = moments['mean_square'][high] / moments['mean_square'][low]
            df1, df2 = moments['anova'].df[high], moments['anova'].df[low]
            tail = (1 - level) / 2
            bounds = [f / stats.f.ppf(1 - tail, df1, df2), f / stats.f.ppf(tail, df1, df2)]
            signal = [max(b - 1., 0.) / (c * d) for b in bounds]          # universe / relative error
            return dict(lower=signal[0] / (1 + signal[0]), upper=signal[1] / (1 + signal[1]), f=float(f),
                        df1=int(df1), df2=int(df2), level=level)
    return None


def _baseline(prep, plan):
    person = set(plan['closure']['p'])
    return {f: int(max(1, round(v))) for f, v in prep['sizes'].items() if f not in person}


def _summarise(estimate, plan, sizes, scope, level, prep):
    table = estimate['table']
    total = table.used.sum()
    table['percent'] = 100 * table.used / total if total > 0 else np.nan
    table.insert(0, 'source', [plan['labels'][t] for t in table.index])
    try:
        values = coefficients(table.used, plan, sizes, scope)
    except GTheoryError as exc:
        estimate['coefficients'], estimate['reason'] = None, str(exc)
        return estimate
    estimate['reason'] = None
    if estimate.get('covariance') is not None and (table.raw > 0).all():
        g, phi = _gradient(plan, sizes, scope, values)
        v = estimate['covariance'].to_numpy(float)
        values.update(g_se=float(np.sqrt(g @ v @ g)), phi_se=float(np.sqrt(phi @ v @ phi)))
    if 'anova' in estimate:
        interval = exact_g_interval(estimate, plan, sizes, scope, level)
        if interval:
            values.update(g_lower=interval['lower'], g_upper=interval['upper'])
            estimate['g_interval'] = interval
    estimate['coefficients'] = values
    return estimate


def analyze(data, design, columns, score, estimators=(ANOVA, REML), moment_method=HENDERSON1, fixed=(), replicated=None,
            scope='within', level=.95, profile=False):
    """G study. Each estimator is computed and reported separately; none replaces another."""
    if not estimators or set(estimators) - {ANOVA, REML} or moment_method not in (HENDERSON1, HENDERSON3):
        raise GTheoryError('Geçersiz kestirim yöntemi.')
    _check_level(level)
    plan = design_plan(design, fixed, replicated)
    try:
        error_structure(plan, scope)
    except GTheoryError as exc:
        if scope != 'within':
            raise
        plan['coefficient_reason'] = str(exc)
    prep = prepare(data, plan, columns, score)
    _check_aliases(prep, plan)
    sizes = _baseline(prep, plan)
    estimates, refused = {}, {}
    for name in dict.fromkeys(estimators):
        try:
            estimate = _moments(prep, plan, moment_method, level) if name == ANOVA else _reml(prep, plan, level, profile)
            estimates[name] = _summarise(estimate, plan, sizes, scope, level, prep)
        except GTheoryError as exc:
            refused[name] = str(exc)
    if not estimates:
        raise GTheoryError(' '.join(dict.fromkeys(refused.values())))
    counts = pd.DataFrame([dict(facet=f, levels=prep['levels'][f], per_person=prep['sizes'][f],
                                nested_in=','.join(plan['parents'].get(f, [])), fixed=f in plan['fixed'])
                           for f in plan['facets']])
    return dict(plan=plan, estimates=estimates, refused=refused, sizes=sizes, counts=counts, balanced=prep['balanced'],
                observations=prep['observations'], missing=prep['missing'], notes=prep['notes'], mean=prep['centre'],
                cells=int(prep['full'].max()) + 1, scope=scope, level=level,
                settings=dict(design=plan['name'], columns=dict(columns), score=score, estimators=list(estimates),
                              moment_method=moment_method, fixed=plan['fixed'], replicated=plan['replicated'],
                              profile=bool(profile), level=float(level), scope=scope))


# ------------------------------------------------------------------ D studies
def _used(result, estimator):
    if estimator not in result['estimates']:
        raise GTheoryError(result['refused'].get(estimator, 'Bu kestirici çalıştırılmadı.'))
    return result['estimates'][estimator]['table'].used


def decision_facets(plan):
    """Facets whose number of levels may change in a D study."""
    return _decision_facets(plan)


def _decision_facets(plan):
    person = set(plan['closure']['p'])
    return [f for f in plan['facets'] if f not in person and f not in plan['fixed']] + (['rep'] if plan['replicated'] else [])


def _count(v):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v) or v < 1 or int(v) != v:
        raise GTheoryError('Düzey ve birey sayıları pozitif tam sayı olmalıdır.')
    return int(v)


def _grid(result, scenarios):
    free = decision_facets(result['plan'])
    if set(scenarios) - set(free):
        raise GTheoryError('Yalnız rastgele yüzeylerin büyüklüğü değiştirilebilir.')
    choices = []
    for f in free:
        values = [_count(v) for v in scenarios.get(f, [result['sizes'][f]])]
        if not values or min(values) < 1 or max(values) > 10_000:
            raise GTheoryError('Senaryo değerleri 1 ile 10000 arasında tam sayı olmalıdır.')
        choices.append(sorted(set(values)))
    if np.prod([len(c) for c in choices], dtype=float) > 200_000:
        raise GTheoryError('Senaryo sayısı sınırı aşıyor; daha az değer girin.')
    fixed = {f: v for f, v in result['sizes'].items() if f not in free}
    grid = pd.DataFrame(list(itertools.product(*choices)), columns=free)
    return grid.assign(**fixed)


def _evaluate(result, estimator, grid):
    used, plan = _used(result, estimator), result['plan']
    role = error_structure(plan, result['scope'])
    person = set(plan['closure']['p'])
    share = {}
    for t in role:
        divisor = np.ones(len(grid))
        for f in _facets(plan, t) - person:
            divisor = divisor * grid[f].to_numpy(float)
        share[t] = float(used[t]) / divisor
    pick = lambda *kinds: sum((share[t] for t in role if role[t] in kinds), np.zeros(len(grid)))
    u, r, a = pick('universe'), pick('relative'), pick('relative', 'absolute')
    if u.min() <= 0:
        raise GTheoryError('Evren puanı varyansı sıfır kestirildi; güvenirlik katsayıları tanımsızdır.')
    return grid.assign(universe=u, relative_error=r, absolute_error=a, relative_sem=np.sqrt(r), absolute_sem=np.sqrt(a),
                       g=u / (u + r), phi=u / (u + a))


def d_study(result, estimator, scenarios):
    """Every combination of the requested facet sizes."""
    return _evaluate(result, estimator, _grid(result, scenarios))


def _distinct(plan, facet, grid, persons, counts):
    """Distinct levels of a facet in the whole study (nested levels are counted in every parent)."""
    closure = set(plan['closure'][facet])
    # Persons are the total across strata. A separate facet nested only
    # in strata must instead be charged once inside each observed stratum.
    shared = closure & set(plan['strata'])
    if 'p' in closure:
        total = np.full(len(grid), persons, dtype=float)
    elif shared:
        parents = [f for f in shared if not any(f != g and f in plan['closure'][g] for g in shared)]
        if len(parents) != 1:
            raise GTheoryError('İç içe katmanlarda farklı düzeylerin toplam maliyeti belirlenemedi.')
        total = np.full(len(grid), counts[parents[0]], dtype=float)
    else:
        total = np.ones(len(grid))
    for f in closure - set(plan['closure']['p']):
        total *= grid[f].to_numpy(float)
    return total


def optimize(result, estimator, scenarios, target=.80, criterion='g', budget=None, persons=100, observation_cost=1., level_costs=None):
    """Exhaustive search of an explicit candidate set.

    Cost = observation_cost x all observations + sum over facets of (cost per level x distinct levels).
    """
    if criterion not in ('g', 'phi') or not 0 < target < 1:
        raise GTheoryError('Hedef katsayı 0 ile 1 arasında olmalıdır.')
    persons = _count(persons)
    plan, level_costs = result['plan'], dict(level_costs or {})
    numbers = [observation_cost, *level_costs.values(), *([budget] if budget is not None else [])]
    if any(not np.isfinite(v) or v < 0 for v in numbers) or persons < 1:
        raise GTheoryError('Maliyet ve bütçe değerleri negatif olamaz.')
    table = d_study(result, estimator, scenarios)
    person = set(plan['closure']['p'])
    per_person = np.ones(len(table))
    for f in [*[f for f in plan['facets'] if f not in person], *(['rep'] if plan['replicated'] else [])]:
        per_person = per_person * table[f].to_numpy(float)
    cost = observation_cost * persons * per_person
    for f, value in level_costs.items():
        if f not in plan['facets']:
            raise GTheoryError('Maliyet tanımlanan yüzey desende yok.')
        cost = cost + value * _distinct(plan, f, table, float(persons), result['counts'].set_index('facet').levels)
    table = table.assign(observations=persons * per_person, cost=cost)
    free = decision_facets(plan)
    met = table[table[criterion] >= target - 1e-12]
    cheapest = met.sort_values(['cost', criterion, *free], ascending=[True, False, *[True] * len(free)], kind='stable').head(1)
    # Componentwise minimal designs: no facet can be reduced without missing the target.
    values = met[free].to_numpy()
    minimal = np.array([not np.any(np.all(values <= v, 1) & np.any(values < v, 1)) for v in values], bool)
    best = None
    if budget is not None:
        inside = table[table.cost <= budget * (1 + 1e-12)]
        best = inside.sort_values([criterion, 'cost', *free], ascending=[False, True, *[True] * len(free)], kind='stable').head(1)
    return dict(candidates=table, cheapest=cheapest, minimal=met.loc[minimal].sort_values(['cost', *free], kind='stable'),
                within_budget=best, target=target, criterion=criterion, budget=budget, persons=persons)


def required_sizes(result, estimator, target=.80, criterion='g', limit=1000):
    """Smallest size of each facet, the others unchanged. A target above the asymptote is reported as unreachable."""
    if criterion not in ('g', 'phi') or not 0 < target < 1:
        raise GTheoryError('Hedef katsayı 0 ile 1 arasında olmalıdır.')
    rows = []
    for f in decision_facets(result['plan']):
        table = d_study(result, estimator, {f: range(1, limit + 1)})
        reached = table[table[criterion] >= target - 1e-12]
        rows.append(dict(facet=f, current=result['sizes'][f], required=int(reached[f].min()) if len(reached) else None,
                         coefficient=float(reached[criterion].iloc[0]) if len(reached) else np.nan,
                         largest=float(table[criterion].iloc[-1])))
    return pd.DataFrame(rows)


def phi_lambda(result, estimator, cuts, sizes=None):
    """Brennan-Kane index of dependability for cut scores with the bias-corrected squared distance."""
    plan, estimate = result['plan'], result['estimates'].get(estimator)
    if estimate is None or not estimate.get('coefficients'):
        raise GTheoryError('Kesme puanı katsayısı için geçerli hata varyansları gerekir.')
    if plan['strata'] or plan['fixed']:
        raise GTheoryError('Kesme puanı katsayısı yalnız bireylerin yuvalanmadığı ve bütün yüzeylerin rastgele olduğu '
                           'desenlerde sunulur.')
    if set(sizes or {}) - set(decision_facets(plan)):
        raise GTheoryError('Yalnız rastgele yüzeylerin büyüklüğü değiştirilebilir.')
    values = coefficients(estimate['table'].used, plan, {**result['sizes'], **{k: _count(v) for k, v in (sizes or {}).items()}}, result['scope'])
    if estimator == REML:
        mean, variance = estimate['diagnostics']['mean'], estimate['diagnostics']['mean_variance']
        if mean is None:
            raise GTheoryError('Bu veri büyüklüğünde ortalamanın örnekleme varyansı hesaplanmadı.')
    elif result['balanced']:
        observed = coefficients(estimate['table'].used, plan, result['sizes'], result['scope'])
        persons = float(result['counts'].set_index('facet').levels['p'])
        mean = result['mean']
        variance = (observed['universe'] + observed['relative_error']) / persons
        facets = observed['absolute_error'] - observed['relative_error']
        variance += facets
    else:
        raise GTheoryError('Dengesiz veride kesme puanı katsayısı için REML kestirimini kullanın.')
    rows = []
    for cut in cuts:
        if not np.isfinite(cut):
            raise GTheoryError('Kesme puanı sonlu bir sayı olmalıdır.')
        distance = (mean - cut) ** 2 - variance
        top = values['universe'] + distance
        rows.append(dict(cut=float(cut), mean=mean, phi_lambda=top / (top + values['absolute_error']) if top > 0 else np.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ multivariate
def _psd(matrix):
    values = np.linalg.eigvalsh(matrix)
    return bool(values[0] >= -1e-9 * max(values[-1], 0.) and values[-1] > 0)


def multivariate(data, design, columns, score, dimension, independent=(), weights=None, sizes=None, fixed=(), replicated=None):
    """Multivariate G study for balanced designs by expected mean products.

    ``independent`` facets have different levels in each dimension (for example each subtest has its own items);
    all other facets are linked. Covariance components exist only for effects made of linked facets. Independent
    facets are averaged first, which leaves an ordinary balanced design in the linked facets.
    """
    plan = design_plan(design, fixed, replicated)
    if plan['fixed']:
        raise GTheoryError('Çok değişkenli çözümlemede bütün yüzeyler rastgele olmalıdır.')
    if plan['strata']:
        raise GTheoryError('Çok değişkenli çözümlemede bireyler başka bir yüzeyin içinde yuvalanamaz.')
    if 'p' in independent or set(independent) - set(plan['facets']):
        raise GTheoryError('Bağımsız yüzey tanımı geçersiz.')
    if plan['replicated']:
        raise GTheoryError('Çok değişkenli çözümlemede hücre başına tek gözlem gerekir.')
    independent = {f for f in plan['facets'] if set(plan['closure'][f]) & set(independent)}
    if dimension in (*columns.values(), score) or dimension not in data:
        raise GTheoryError('Boyut sütunu ayrı bir sütun olmalıdır.')
    if data[dimension].isna().any():
        raise GTheoryError('Boyut sütununda boş değer var.')
    names = list(dict.fromkeys(data[dimension].astype(str)))
    if data[dimension].nunique() != len(names):
        raise GTheoryError('Aynı metne dönüşen farklı düzey kimlikleri var.')
    if not 2 <= len(names) <= 10:
        raise GTheoryError('İki ile on arasında boyut gerekir.')
    linked = [f for f in plan['facets'] if f not in independent]
    parts, prepared = {}, {}
    for name in names:
        part = data[data[dimension].astype(str) == name]
        prep = prepare(part, plan, columns, score)
        if not prep['balanced'] or prep['missing']:
            raise GTheoryError('Çok değişkenli ANOVA kestirimi her boyutta dengeli ve eksiksiz veri gerektirir.')
        _check_aliases(prep, plan)
        parts[name], prepared[name] = _moments(prep, plan, CLASSICAL, .95), prep
    # Mean of the linked cells, aligned on the original labels
    means = {}
    for name in names:
        prep = prepared[name]
        key = [pd.Series(prep['frame'][f]).map(dict(enumerate(prep['labels'][f]))) for f in linked]
        means[name] = pd.Series(prep['y'] * prep['scale'] + prep['centre']).groupby(key, sort=True).mean()
    first = means[names[0]]
    if any(not first.index.equals(means[n].index) for n in names[1:]):
        raise GTheoryError('Ortak yüzeylerin düzeyleri boyutlar arasında eşleşmiyor.')
    components = plan['components']
    raw = {t: np.zeros((len(names),) * 2) for t in components}
    for j, name in enumerate(names):
        for t in components:
            raw[t][j, j] = parts[name]['table'].raw[t]
    products = {}
    if len(linked) == 1:
        products['p'] = np.cov(np.column_stack([means[n].to_numpy() for n in names]), rowvar=False)
        off = ~np.eye(len(names), dtype=bool)
        raw['p'][off] = products['p'][off]
    else:
        # Averages over independent facets are uncorrelated between dimensions apart from linked effects,
        # so the reduced design keeps the linked covariance components unchanged.
        sub = design_plan({'facets': linked, 'parents': {f: plan['parents'][f] for f in linked if f in plan['parents']},
                           'replicated': False})
        index = first.index.to_frame(index=False).set_axis(linked, axis=1)
        frames = [prepare(index.assign(score=means[n].to_numpy()), sub, {f: f for f in linked}, 'score') for n in names]
        values = [f['y'] * f['scale'] for f in frames]
        rows = sub['random_terms'] + ['_e']
        for a, b in itertools.combinations_with_replacement(range(len(names)), 2):
            _, plus, df, k, _ = _total_sums({**frames[a], 'y': values[a] + values[b]}, sub)
            _, minus, *_ = _total_sums({**frames[a], 'y': values[a] - values[b]}, sub)
            right = np.array([(plus[t] - minus[t]) / 4 for t in rows])          # polarization identity
            solved = np.linalg.solve(np.array([[*k[t], df[t]] for t in rows], float), right)
            for t, value, total in zip(rows, solved, right):
                members = _facets(sub, sub['residual'] if t == '_e' else t)
                term = next(c for c in components if _facets(plan, c) == members)
                matrix = products.setdefault(term, np.zeros((len(names),) * 2))
                matrix[a, b] = matrix[b, a] = total / df[t]
                if a != b:
                    raw[term][a, b] = raw[term][b, a] = value
    used, adjusted = {}, []
    for t in components:
        matrix = raw[t].copy()
        negative = np.diag(matrix) < 0
        if negative.any():
            adjusted.append(plan['labels'][t])
            matrix[negative, :] = matrix[:, negative] = 0.
        used[t] = matrix
    base = {n: _baseline(prepared[n], plan) for n in names}
    if (set(sizes or {}) - set(names) or (weights is not None and set(weights) != set(names))
            or any(set(v) - set(base[n]) for n,v in (sizes or {}).items())):
        raise GTheoryError('Boyut adları, yüzeyler veya ağırlıklar desenle uyuşmuyor.')
    for n in names:
        base[n].update({f: _count(v) for f, v in ((sizes or {}).get(n) or {}).items()})
    for f in linked:
        if f != 'p' and len({base[n][f] for n in names}) > 1:
            raise GTheoryError('Ortak yüzeylerin büyüklüğü bütün boyutlarda aynı olmalıdır.')
    role = error_structure(plan)
    count = len(names)
    universe, relative, absolute = np.zeros((count,) * 2), np.zeros((count,) * 2), np.zeros((count,) * 2)
    for t in components:
        divisor = np.array([_divisor(plan, t, base[n]) for n in names])
        matrix = used[t] / np.sqrt(np.outer(divisor, divisor))
        if role[t] == 'universe':
            universe += matrix
        else:
            absolute += matrix
            if role[t] == 'relative':
                relative += matrix
    w = np.full(count, 1. / count) if weights is None else np.array([float(weights[n]) for n in names])
    if not np.isfinite(w).all() or not np.any(w):
        raise GTheoryError('Bileşik puan ağırlıkları sonlu olmalı ve tümü sıfır olmamalıdır.')
    diagonal = lambda m: np.diag(m).copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        profile = pd.DataFrame(dict(dimension=names, weight=w, universe=diagonal(universe), relative_error=diagonal(relative),
                                    absolute_error=diagonal(absolute)))
        profile['relative_sem'], profile['absolute_sem'] = np.sqrt(profile.relative_error), np.sqrt(profile.absolute_error)
        profile['g'] = (profile.universe / (profile.universe + profile.relative_error)).where(profile.universe > 0)
        profile['phi'] = (profile.universe / (profile.universe + profile.absolute_error)).where(profile.universe > 0)
    valid = {k: _psd(m) or not np.any(m) for k, m in (('universe', universe), ('relative', relative), ('absolute', absolute))}
    valid['universe'] = valid['universe'] and bool(np.all(np.diag(universe) > 0))
    correlation = None
    if valid['universe']:
        candidate = universe / np.sqrt(np.outer(np.diag(universe), np.diag(universe)))
        if np.isfinite(candidate).all() and (np.abs(candidate) <= 1).all():
            correlation = candidate
    composite = None
    u = float(w @ universe @ w)
    # Two length-k dot products. A positive floating-point remainder smaller
    # than their forward roundoff bound cannot identify a nonzero composite.
    steps = 2 * len(w) * np.finfo(float).eps
    error = (steps / (1 - steps)) * (abs(w) @ abs(universe) @ abs(w))
    if valid['universe'] and np.isfinite(u) and u > error:
        composite = dict(universe=u, share=(w * (universe @ w) / u).tolist())
        if valid['relative'] and np.isfinite(w @ relative @ w) and w @ relative @ w >= 0:
            r = float(w @ relative @ w)
            composite.update(relative_error=r, relative_sem=float(np.sqrt(r)), g=u / (u + r))
        if valid['absolute'] and np.isfinite(w @ absolute @ w) and w @ absolute @ w >= 0:
            a = float(w @ absolute @ w)
            composite.update(absolute_error=a, absolute_sem=float(np.sqrt(a)), phi=u / (u + a))
    frame = lambda m: pd.DataFrame(m, index=names, columns=names)
    return dict(plan=plan, dimensions=names, independent=sorted(independent), linked=linked,
                components={t: frame(m) for t, m in raw.items()}, used={t: frame(m) for t, m in used.items()},
                mean_products={t: frame(m) for t, m in products.items()}, adjusted=adjusted, sizes=base, profile=profile,
                universe=frame(universe), relative=frame(relative), absolute=frame(absolute),
                correlation=None if correlation is None else frame(correlation), composite=composite, valid=valid,
                anova={n: parts[n]['anova'] for n in names}, observations=int(sum(prepared[n]['observations'] for n in names)),
                settings=dict(design=plan['name'], columns=dict(columns), score=score, dimension=dimension,
                              independent=sorted(independent), weights=dict(zip(names, w.tolist()))))
