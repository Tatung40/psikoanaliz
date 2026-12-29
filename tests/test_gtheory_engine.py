"""Generalizability engine against formulas written out here; no code of the engine is used for the expected values."""
import itertools
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from core import gtheory as G


def data(design, seed=1, sizes=None, replicates=1, person=3.):
    """Balanced synthetic scores; nested labels repeat inside every parent."""
    plan, rng = G.design_plan(design), np.random.default_rng(seed)
    size = {'p': 5, 'i': 4, 'r': 3, 'o': 2, **(sizes or {})}
    d = pd.DataFrame(list(itertools.product(*[range(size[f]) for f in plan['facets']], range(replicates))), columns=[*plan['facets'], 'k'])
    y = 20. + rng.normal(size=len(d))
    for t in plan['random_terms']:
        code = d.groupby(t.split(':')).ngroup().to_numpy()
        y += (person if t == 'p' else .7) ** .5 * rng.normal(size=code.max() + 1)[code]
    return d.assign(score=y)


def fit(d, design, estimators=('ANOVA',), **options):
    return G.analyze(d, design, {f: f for f in G.design_plan(design)['facets']}, 'score', estimators=estimators, **options)


def crossed(d):
    """p x i mean squares from the textbook sums (Brennan, 2001, ch. 2)."""
    x = d.pivot(index='p', columns='i', values='score').to_numpy(float)
    n, k = x.shape
    row, column, mean = x.mean(1), x.mean(0), x.mean()
    ss = dict(p=k * ((row - mean) ** 2).sum(), i=n * ((column - mean) ** 2).sum(),
              pi=((x - row[:, None] - column + mean) ** 2).sum())
    df = dict(p=n - 1, i=k - 1, pi=(n - 1) * (k - 1))
    return x, ss, df, {t: ss[t] / df[t] for t in ss}


def test_person_by_item_table_components_errors_and_coefficients():
    d = data('p x i', 3)
    x, ss, df, ms = crossed(d)
    n, k = x.shape
    r = fit(d, 'p x i')
    a = r['estimates']['ANOVA']
    np.testing.assert_allclose(a['anova'].ss[:-1], list(ss.values()), rtol=1e-12)
    assert a['anova'].df[:-1].tolist() == list(df.values())
    np.testing.assert_allclose(a['anova'].ms[:-1], list(ms.values()), rtol=1e-12)
    expected = [(ms['p'] - ms['pi']) / k, (ms['i'] - ms['pi']) / n, ms['pi']]
    np.testing.assert_allclose(a['table'].raw, expected, rtol=1e-11)
    used = np.maximum(expected, 0)
    np.testing.assert_allclose(a['table'].percent, 100 * used / used.sum(), rtol=1e-11)
    c = a['coefficients']
    relative, absolute = used[2] / k, (used[1] + used[2]) / k
    np.testing.assert_allclose([c['universe'], c['relative_error'], c['absolute_error'], c['relative_sem'], c['absolute_sem'], c['g'], c['phi']],
                               [used[0], relative, absolute, relative ** .5, absolute ** .5, used[0] / (used[0] + relative),
                                used[0] / (used[0] + absolute)], rtol=1e-11)
    # Hoyt (1941): the coefficient equals Cronbach's alpha.
    alpha = k / (k - 1) * (1 - x.var(0, ddof=1).sum() / x.sum(1).var(ddof=1))
    assert c['g'] == pytest.approx(alpha, abs=1e-12)
    # Feldt (1965) interval for the same coefficient, and the chi-square interval of the residual variance.
    f = ms['p'] / ms['pi']
    assert c['g_lower'] == pytest.approx(max(0., 1 - stats.f.ppf(.975, df['p'], df['pi']) / f), abs=1e-10)
    assert c['g_upper'] == pytest.approx(1 - stats.f.ppf(.025, df['p'], df['pi']) / f, abs=1e-10)
    np.testing.assert_allclose([a['table'].lower.iloc[-1], a['table'].upper.iloc[-1]], ss['pi'] / stats.chi2.ppf([.975, .025], df['pi']), rtol=1e-10)
    variance = {t: 2 * ms[t] ** 2 / (df[t] + 2) for t in ms}               # unbiased for var(MS); Brennan (2001), sec. 6.1
    np.testing.assert_allclose(a['table'].se, [((variance['p'] + variance['pi']) ** .5) / k, ((variance['i'] + variance['pi']) ** .5) / n,
                                               variance['pi'] ** .5], rtol=1e-10)


def indicator(d, members):
    code = d.groupby(list(members)).ngroup().to_numpy()
    return np.eye(code.max() + 1)[code]


@pytest.mark.parametrize('design,replicated', [(d, r) for d in G.DESIGNS for r in ((True,) if G.DESIGNS[d]['replicated'] else (False, True))])
def test_every_design_against_explicit_projections(design, replicated):
    """Sums of squares as projections, expected mean squares as traces, components as the solution of the EMS equations."""
    size = {'p': 3, 'i': 2, 'r': 2, 'o': 2} if len(G.DESIGNS[design]['facets']) == 4 else {'p': 4, 'i': 3, 'r': 2}
    d = data(design, 7, size, 2 if replicated else 1)
    r = fit(d, design, replicated=replicated)
    plan, a = r['plan'], r['estimates']['ANOVA']
    assert r['balanced'] and a['method'] == G.CLASSICAL
    n, y = len(d), d.score.to_numpy()
    members = [set(t.split(':')) for t in plan['random_terms']]
    projections = []
    for own in members:
        z = indicator(d, sorted(own))
        projection = z @ np.linalg.pinv(z) - np.ones((n, n)) / n
        for other, lower in zip(members, projections):
            if other < own:
                projection = projection - lower
        projections.append(projection)
    projections.append(np.eye(n) - np.ones((n, n)) / n - sum(projections))
    covariance = [z @ z.T for z in (indicator(d, sorted(own)) for own in members)] + [np.eye(n)]
    ss, df = [float(y @ q @ y) for q in projections], [np.trace(q) for q in projections]
    ems = np.array([[np.trace(q @ v) / f for v in covariance] for q, f in zip(projections, df)])
    np.testing.assert_allclose(a['anova'].ss[:-1], ss, rtol=1e-8, atol=1e-8 * sum(ss))
    np.testing.assert_allclose(a['anova'].df[:-1], df, atol=1e-8)
    np.testing.assert_allclose(a['ems'].to_numpy(float), ems, atol=1e-8)
    raw = np.linalg.solve(ems, np.divide(ss, df))
    np.testing.assert_allclose(a['table'].raw, raw, atol=1e-8 * np.abs(raw).sum())
    assert a['anova'].ss.iloc[-1] == pytest.approx(((y - y.mean()) ** 2).sum(), rel=1e-9) and a['anova'].df.iloc[-1] == n - 1
    # Universe, relative and absolute error from the definition: which effects change when the facets are resampled.
    person = {'p', *plan['parents'].get('p', [])} if 'p' in plan['parents'] else {'p'}
    if a['coefficients'] and not plan['strata']:
        count = {**size, 'rep': 2 if replicated else 1}
        u = rel = absolute = 0.
        for own, v in zip([*members, set(plan['facets']) | ({'rep'} if replicated else set())], np.maximum(a['table'].used, 0)):
            share = v / np.prod([count[f] for f in own - person])
            if own == {'p'}:
                u += share
            else:
                absolute += share
                rel += share if 'p' in own else 0.
        np.testing.assert_allclose([a['coefficients'][k] for k in ('universe', 'relative_error', 'absolute_error')], [u, rel, absolute], rtol=1e-9)


def test_negative_component_is_reported_raw_and_used_as_zero():
    x = pd.DataFrame(np.array([[1., 2, 3], [2, 3, 1], [3, 1, 2], [1, 3, 3]])).melt(ignore_index=False, var_name='i', value_name='score').reset_index(names='p')
    a = fit(x, 'p x i')['estimates']['ANOVA']
    _, _, _, ms = crossed(x)
    assert a['table'].raw.iloc[0] == pytest.approx((ms['p'] - ms['pi']) / 3) and a['table'].raw.iloc[0] < 0
    assert a['table'].used.iloc[0] == 0 and a['coefficients'] is None and a['reason']


def test_fixed_facet_enters_the_universe_score_or_is_refused():
    d = data('p x i x r', 5)
    r = fit(d, 'p x i x r', fixed=('i',))
    a = r['estimates']['ANOVA']
    v, n = a['table'].used, r['sizes']
    assert a['coefficients']['universe'] == pytest.approx(v['p'] + v['p:i'] / n['i'], rel=1e-12)
    assert a['coefficients']['relative_error'] == pytest.approx(v['p:r'] / n['r'] + v.iloc[-1] / (n['i'] * n['r']), rel=1e-12)
    # One observation per person and fixed item: interaction and error cannot be separated, so no coefficient is given.
    single = fit(data('p x i', 5), 'p x i', fixed=('i',))
    assert single['estimates']['ANOVA']['coefficients'] is None and single['estimates']['ANOVA']['reason']


def test_nested_levels_are_counted_in_every_parent():
    r = fit(data('p x (r:i)', 2, {'p': 12}), 'p x (r:i)')
    out = G.optimize(r, 'ANOVA', {'i': [2, 3], 'r': [1, 2]}, target=.5, persons=10, observation_cost=1., level_costs={'i': 7., 'r': 11.})
    t = out['candidates'].set_index(['i', 'r'])
    for i, n in itertools.product([2, 3], [1, 2]):
        assert t.cost[i, n] == 10 * i * n + 7 * i + 11 * i * n
        v = r['estimates']['ANOVA']['table'].used
        relative = v['p:i'] / i + v.iloc[-1] / (i * n)
        assert t.g[i, n] == pytest.approx(v['p'] / (v['p'] + relative), rel=1e-12)
        assert t.phi[i, n] == pytest.approx(v['p'] / (v['p'] + relative + v['i'] / i + v['i:r'] / (i * n)), rel=1e-12)


@pytest.mark.parametrize('criterion', ['g', 'phi'])
def test_optimisation_equals_enumeration(criterion):
    r = fit(data('p x i x r', 11, {'p': 15}), 'p x i x r')
    grid = {'i': range(1, 9), 'r': range(1, 6)}
    out = G.optimize(r, 'ANOVA', grid, target=.75, criterion=criterion, budget=300., persons=20, observation_cost=.5, level_costs={'i': 3., 'r': 20.})
    rows = [(i, n, .5 * 20 * i * n + 3 * i + 20 * n, G.coefficients(r['estimates']['ANOVA']['table'].used, r['plan'], {**r['sizes'], 'i': i, 'r': n})[criterion])
            for i, n in itertools.product(*grid.values())]
    met = [x for x in rows if x[3] >= .75 - 1e-12]
    best = min(met, key=lambda x: (x[2], -x[3]))
    assert tuple(out['cheapest'][['i', 'r']].iloc[0]) == best[:2]
    minimal = {x[:2] for x in met if not any(y[0] <= x[0] and y[1] <= x[1] and y[:2] != x[:2] for y in met)}
    assert set(map(tuple, out['minimal'][['i', 'r']].to_numpy())) == minimal
    inside = max((x for x in rows if x[2] <= 300), key=lambda x: (x[3], -x[2]))
    assert tuple(out['within_budget'][['i', 'r']].iloc[0]) == inside[:2]
    needed = G.required_sizes(r, 'ANOVA', .75, criterion).set_index('facet')
    first = next((i for i in range(1, 1001) if G.coefficients(r['estimates']['ANOVA']['table'].used, r['plan'], {**r['sizes'], 'i': i})[criterion] >= .75), None)
    assert (None if pd.isna(needed.required['i']) else int(needed.required['i'])) == first
    # Without a design that reaches the target, nothing is proposed.
    none = G.optimize(r, 'ANOVA', {'i': [1], 'r': [1]}, target=.99, criterion=criterion)
    assert none['cheapest'].empty and none['minimal'].empty


@pytest.mark.parametrize('design', ['p x i x r', 'p x (r:i)', '(p:r) x i'])
@pytest.mark.parametrize('method', [G.HENDERSON1, G.HENDERSON3])
def test_order_labels_location_and_scale(design, method):
    d = data(design, 4, {'p': 8})
    d = d[np.random.default_rng(0).random(len(d)) > .1].reset_index(drop=True)
    base = fit(d, design, moment_method=method)['estimates']['ANOVA']
    shuffled = d.sample(frac=1, random_state=3)
    for f in G.design_plan(design)['facets']:
        shuffled[f] = shuffled[f].map(lambda v: f'level {9 - v}')
    for other, factor in ((shuffled, 1.), (d.assign(score=d.score * 1e5 - 3e6), 1e10), (d.assign(score=d.score * 1e-4), 1e-8)):
        again = fit(other, design, moment_method=method)['estimates']['ANOVA']
        np.testing.assert_allclose(again['table'].raw / factor, base['table'].raw, atol=1e-7 * base['table'].raw.abs().sum())
        if base['coefficients']:
            assert again['coefficients']['phi'] == pytest.approx(base['coefficients']['phi'], abs=1e-7)


def test_henderson_methods_are_unbiased_quadratic_forms_and_differ_when_unbalanced():
    d = data('p x i x r', 6, {'p': 7})
    d = d[np.random.default_rng(1).random(len(d)) > .15].reset_index(drop=True)
    one, three = (fit(d, 'p x i x r', moment_method=m)['estimates']['ANOVA'] for m in (G.HENDERSON1, G.HENDERSON3))
    assert not np.allclose(one['table'].raw, three['table'].raw)
    for a in (one, three):
        np.testing.assert_allclose(a['ems'].to_numpy(float) @ a['table'].raw.to_numpy(), a['anova'].ms[:-1], rtol=1e-8, atol=1e-8)
    # A balanced design has one answer.
    b = data('p x i x r', 6)
    np.testing.assert_allclose(fit(b, 'p x i x r', moment_method=G.HENDERSON1)['estimates']['ANOVA']['table'].raw,
                               fit(b, 'p x i x r', moment_method=G.HENDERSON3)['estimates']['ANOVA']['table'].raw, rtol=1e-12)


@pytest.mark.parametrize('change', ['duplicate', 'nested', 'constant', 'text', 'label', 'one level', 'confounded'])
def test_unusable_data_are_refused_with_a_reason(change):
    d = data('p x i x r', 8)
    if change == 'duplicate':
        d = pd.concat([d, d.iloc[:1]])
    if change == 'nested':
        d['r'] = d.i * 10 + d.r
    if change == 'constant':
        d['score'] = 4.
    if change == 'text':
        d['score'] = d.score.astype(str); d.loc[0, 'score'] = 'high'
    if change == 'label':
        d['i'] = d.i.astype(float); d.loc[0, 'i'] = np.nan
    if change == 'one level':
        d = d[d.r == 0]
    if change == 'confounded':                       # every cell of persons and raters holds a single item
        d = d[(d.p + d.r) % 3 == d.i % 3].drop_duplicates(['p', 'r'])
    with pytest.raises(G.GTheoryError):
        fit(d, 'p x i x r')


def test_rows_without_a_score_are_missing_cells_and_large_data_are_accepted():
    d = data('p x i x r', 9, {'p': 60, 'i': 6, 'r': 4})
    assert len(d) > 500
    whole = fit(d, 'p x i x r')
    assert whole['observations'] == len(d) and whole['estimates']['ANOVA']['coefficients']
    d.loc[[0, 5], 'score'] = np.nan
    r = fit(d, 'p x i x r')
    dropped = fit(d.dropna(), 'p x i x r')
    assert r['missing'] == 2 and not r['balanced']
    np.testing.assert_allclose(r['estimates']['ANOVA']['table'].raw, dropped['estimates']['ANOVA']['table'].raw, rtol=1e-12)


def test_dependability_for_a_cut_score():
    d = data('p x i', 3, {'p': 20})
    r = fit(d, 'p x i')
    v = r['estimates']['ANOVA']['table'].used.to_numpy()
    n, k = 20, 4
    absolute = (v[1] + v[2]) / k
    spread = v[0] / n + v[1] / k + v[2] / (n * k)            # variance of the grand mean
    for cut in (18., 21.):
        distance = (d.score.mean() - cut) ** 2 - spread
        expected = (v[0] + distance) / (v[0] + distance + absolute)
        assert G.phi_lambda(r, 'ANOVA', [cut]).phi_lambda.iloc[0] == pytest.approx(expected, abs=1e-12)


def test_multivariate_components_and_composite():
    rng = np.random.default_rng(12)
    person = rng.multivariate_normal([0, 0], [[2., 1.2], [1.2, 1.5]], 30)
    rows = [(p, i, name, 10 + person[p, v] + rng.normal()) for v, name in enumerate('AB') for p in range(30) for i in range(5)]
    d = pd.DataFrame(rows, columns=['p', 'i', 'part', 'score'])
    columns = {'p': 'p', 'i': 'i'}
    linked = G.multivariate(d, 'p x i', columns, 'score', 'part', weights={'A': .6, 'B': .4})
    x = {n: g.pivot(index='p', columns='i', values='score').to_numpy() for n, g in d.groupby('part')}
    e = {n: v - v.mean(1, keepdims=True) - v.mean(0) + v.mean() for n, v in x.items()}
    residual = np.array([[(e[a] * e[b]).sum() / (29 * 4) for b in 'AB'] for a in 'AB'])
    means = 5 * np.cov(x['A'].mean(1), x['B'].mean(1))
    universe = (means - residual) / 5
    np.testing.assert_allclose(linked['components']['p'], universe, atol=1e-10)
    np.testing.assert_allclose(linked['components'][linked['plan']['components'][-1]], residual, atol=1e-10)
    w = np.array([.6, .4])
    c = linked['composite']
    assert c['g'] == pytest.approx(w @ universe @ w / (w @ universe @ w + w @ residual @ w / 5), abs=1e-10)
    # Different items in each part: item and residual effects are uncorrelated between the parts.
    independent = G.multivariate(d, 'p x i', columns, 'score', 'part', independent=('i',))
    assert independent['components']['p'].iloc[0, 1] == pytest.approx(np.cov(x['A'].mean(1), x['B'].mean(1))[0, 1], abs=1e-12)
    assert independent['components'][independent['plan']['components'][-1]].iloc[0, 1] == 0


def test_multivariate_matrix_that_is_not_a_covariance_matrix_gives_no_composite():
    rng = np.random.default_rng(2)
    shared = rng.normal(size=12)
    d = pd.concat([pd.DataFrame(dict(p=np.repeat(np.arange(12), 3), i=np.tile(np.arange(3), 12), part=n)).assign(
        score=lambda f, k=k: k * shared[f.p] + rng.normal(size=36) * 2.2) for n, k in (('A', 1.), ('B', 1.), ('C', -1.))])
    found = False
    for seed in range(200):
        noise = np.random.default_rng(seed).normal(size=len(d))
        r = G.multivariate(d.assign(score=d.score * .4 + noise), 'p x i', {'p': 'p', 'i': 'i'}, 'score', 'part', independent=('i',))
        smallest = np.linalg.eigvalsh(r['universe'].to_numpy())[0]
        if smallest < -.05:
            found = True
            assert not r['valid']['universe'] and r['composite'] is None
    assert found


def test_missing_r_refuses_reml_and_never_substitutes(monkeypatch):
    monkeypatch.setattr(G.shutil, 'which', lambda name: None)
    d = data('p x i', 3)
    r = fit(d, 'p x i', (G.ANOVA, G.REML))
    assert list(r['estimates']) == [G.ANOVA] and 'R bulunamadı' in r['refused'][G.REML]
    with pytest.raises(G.GTheoryError, match='R bulunamadı'):
        fit(d, 'p x i', (G.REML,))


def available():
    r = shutil.which('Rscript')
    return bool(r) and subprocess.run([r, '-e', 'stopifnot(getNamespaceVersion("lme4") == package_version("2.1-0"), requireNamespace("jsonlite"))'],
                                      capture_output=True, timeout=60).returncode == 0


def test_scoring_reaches_the_restricted_maximum_from_a_distant_start():
    """For balanced data with positive components the restricted maximum is the ANOVA solution, so no R is needed."""
    for design, seed in (('p x i', 3), ('p x (r:i)', 2)):
        for seed in range(seed, seed + 50):
            d, plan = data(design, seed, {'p': 12}), G.design_plan(design)
            prep = G.prepare(d, plan, {f: f for f in plan['facets']}, 'score')
            anova = fit(d, design)['estimates']['ANOVA']['table'].raw.to_numpy() / prep['scale'] ** 2
            if (anova > 0).all():
                break
        start = anova * np.resize([1.6, .5], len(anova))
        values, state, steps = G._finish(prep, plan, start)
        assert steps > 0 and state['loglik'] > G._restricted_state(prep, plan, start)['loglik']
        np.testing.assert_allclose(values, anova, atol=1e-5 * anova.sum())


def test_recorded_evidence_belongs_to_this_engine_and_covers_the_protocol():
    import hashlib
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    folder = root / 'validation/gtheory_rebuild'
    protocol, evidence, extra = (json.loads((folder / f).read_text()) for f in ('PROTOCOL.json', 'EVIDENCE.json', 'EVIDENCE_EXTRA.json'))
    audit = json.loads((root/'validation/gtheory_audit/engine.json').read_text(encoding='utf8'))
    engine = (root/'core/gtheory.py').read_bytes()
    assert hashlib.sha256(engine).hexdigest() == audit['current'], 'engine changed: repeat the validation'
    lines = engine.decode().splitlines(True)
    for edit in reversed(audit['reverse']):
        i = edit['at']
        after = edit['new'].splitlines(True)
        assert lines[i:i+len(after)] == after
        lines[i:i+len(after)] = edit['old'].splitlines(True)
    assert evidence['engine_sha256'] == audit['parent'] == hashlib.sha256(''.join(lines).encode()).hexdigest()
    assert evidence['unexplained'] == 0 and extra['failures'] == 0
    assert {(r['design'], r['estimator']) for r in evidence['matrix']} == {(d, e) for d in protocol['designs'] for e in (G.ANOVA, G.REML)}
    assert set(protocol['designs']) == set(G.DESIGNS)
    assert all(p['engine_loglik'] > p['lme4_loglik'] for p in evidence['explained'])

@pytest.mark.parametrize("level",[0., .5, 1., np.nan, np.inf, True, "90"])
def test_unsupported_level(level):
    with pytest.raises(G.GTheoryError):
        fit(data("p x i"),"p x i",level=level)


def test_profile_identity_and_level():
    plan = G.design_plan("p x i")
    c = plan["components"]
    d = dict(profile_level=.90, profile_variance=dict.fromkeys(c,2.))
    limits = pd.DataFrame(dict(source=c, lower=[1.,.8,.5], upper=[3.,3.,4.]))
    assert G._checked_profile(d, limits, plan, .95, 4.) is None
    assert G._checked_profile(d, limits.iloc[1:], plan, .9, 4.) is None
    assert G._checked_profile(d, limits.assign(lower=2.1), plan, .9, 4.) is None
    good = G._checked_profile(d, limits.iloc[::-1], plan, .9, 4.)
    np.testing.assert_allclose(good.lower, [4.,3.2,2.])


def test_inadmissible_correlation_and_zero_weight_contrast():
    x = data("p x i")
    z = .75*(x.i-1.5)*(x.p-2)
    def pair(sign):
        return pd.concat([x.assign(score=x.p+z,dim="A"),x.assign(score=x.p+sign*z,dim="B")])
    def mv(sign,**kw):
        return G.multivariate(pair(sign),"p x i",dict(p="p",i="i"),"score","dim",**kw)
    r=mv(-1)
    assert np.linalg.det(r["universe"])<0
    assert r["correlation"] is None and r["composite"] is None
    s=mv(1,weights={"A":1,"B":-1})
    assert s["valid"]["universe"] and s["composite"] is None
    with pytest.raises(G.GTheoryError):
        mv(1,sizes={"A":{"i":1.7},"B":{"i":1.7}})


def test_no_truncation_of_d_study_counts_or_nonfinite_costs():
    r=fit(data("p x i"),"p x i")
    for v in [True, -1., 0., np.nan, 1.7]:
        with pytest.raises(G.GTheoryError):
            G.d_study(r,"ANOVA",{"i":[v]})
        with pytest.raises(G.GTheoryError):
            G.optimize(r,"ANOVA",{"i":[2]},persons=v)


def test_costs_across_strata_and_nested_person_ids():
    d = data("(p:i) x r", 3)
    r = fit(d,"(p:i) x r")
    cost = G.optimize(r,"ANOVA",{"r":[2]},persons=20,level_costs={"p":3,"i":4,"r":5})["candidates"]
    assert cost.cost.iloc[0] == 40+20*3+4*4+2*5


def test_same_terms_and_estimates_after_equivalent_ordering():
    design = "p x i x r x o"
    d = data(design, 7)
    new = {**G.DESIGNS[design], "facets":list("roip")}
    a = fit(d,design)
    b = G.analyze(d.iloc[::-1],new,{f:f for f in "roip"},"score",estimators=("ANOVA",))
    assert a["plan"]["components"]==b["plan"]["components"]
    np.testing.assert_allclose(a["estimates"]["ANOVA"]["table"].raw, b["estimates"]["ANOVA"]["table"].raw,atol=1e-9)
