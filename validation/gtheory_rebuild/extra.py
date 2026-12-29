"""Multivariate, interval, cut-score and package comparisons. Usage: extra.py OUTPUT_DIR; Rscript extra.R OUTPUT_DIR; extra.py --compare OUTPUT_DIR [EVIDENCE]"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from core import gtheory as G

HERE = Path(__file__).resolve().parent
TOLERANCE = json.loads((HERE / 'PROTOCOL.json').read_text())['tolerances']
MULTIVARIATE = [('p x i', (), 2, 0), ('p x i', ('i',), 3, 1), ('p x i x r', ('i',), 2, 1), ('p x i x r', (), 3, 0),
                ('p x i x r', ('i', 'r'), 2, 1), ('p x (r:i)', (), 2, 0), ('p x (r:i)', ('i',), 2, 1), ('r:(p x i)', (), 2, 0),
                ('i:p', (), 2, 0), ('i:p', ('i',), 2, 1), ('p x i x r x o', ('i',), 2, 0), ('p x (r:i)', ('r',), 2, 0)]


def multivariate_data(design, independent, dims, unequal, seed):
    rng, plan = np.random.default_rng(seed), G.design_plan(design)
    facets = plan['facets']
    free = {f for f in facets if set(plan['closure'][f]) & set(independent)}
    size = {'p': 12, 'i': 4, 'r': 3, 'o': 2}
    root = rng.normal(size=(dims, dims)) * .4 + np.eye(dims)
    base = pd.DataFrame(list(itertools.product(*[range(size[f]) for f in facets])), columns=facets)
    linked, own = {}, []
    for t in plan['components']:
        if not set(t.split(':')) & free:
            code = G._codes(base, t.split(':'))
            linked[t] = ((3. if t == 'p' else .8) ** .5 * rng.normal(size=(code.max() + 1, dims)) @ root.T, code)
    for v in range(dims):
        d = base.copy()
        y = 20. + v + sum(e[c, v] for e, c in linked.values())
        for t in plan['components']:
            if t not in linked:
                code = G._codes(base, t.split(':'))
                y = y + .9 * rng.normal(size=code.max() + 1)[code]
        d = d.assign(score=y, dim=f'D{v + 1}')
        if unequal and v:                       # another number of independent levels in later dimensions
            for f in independent:
                d = d[d[f] < size[f] - 1]
        own.append(d)
    return pd.concat(own, ignore_index=True)


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    out = dict(multivariate=[], intervals=[], cuts=[])
    for n, (design, independent, dims, unequal) in enumerate(MULTIVARIATE):
        for seed in (1, 2):
            data = multivariate_data(design, independent, dims, unequal, 100 * n + seed)
            weights = {f'D{v + 1}': w for v, w in enumerate((.5, .3, .2)[:dims])}
            facets = G.DESIGNS[design]['facets']
            r = G.multivariate(data, design, {f: f for f in facets}, 'score', 'dim', independent, weights)
            name = f'mv{len(out["multivariate"])}.csv'
            data.to_csv(folder / name, index=False)
            out['multivariate'].append(dict(
                file=name, design=design, facets=r['plan']['facets'], components=r['plan']['components'], linked=r['linked'],
                independent=r['independent'], weights=list(weights.values()), sizes=[r['sizes'][d] for d in r['dimensions']],
                roles=G.error_structure(r['plan']), closure=list(r['plan']['closure']['p']),
                sets={t: sorted(G._facets(r['plan'], t)) for t in r['plan']['components']},
                raw={t: m.to_numpy().tolist() for t, m in r['components'].items()}, adjusted=r['adjusted'],
                products={t: m.to_numpy().tolist() for t, m in r['mean_products'].items()},
                universe=r['universe'].to_numpy().tolist(), relative=r['relative'].to_numpy().tolist(),
                absolute=r['absolute'].to_numpy().tolist(), composite=r['composite'], valid=r['valid'],
                correlation=None if r['correlation'] is None else r['correlation'].to_numpy().tolist(),
                g=r['profile'].g.tolist(), phi=r['profile'].phi.tolist()))
    from validation.gtheory_rebuild.cases import layout, simulate
    for design in ('p x i', 'p x r', 'i:p', 'p x (r:i)', 'p x (i:r)', 'r:i:p', 'i:r:p', '(p:i) x r'):
        for seed in (3, 4):
            data = simulate(design, layout(design), 9000 + seed, {})
            facets = G.DESIGNS[design]['facets']
            r = G.analyze(data, design, {f: f for f in facets}, 'score', estimators=('ANOVA',))
            e = r['estimates']['ANOVA']
            if e['coefficients'] and 'g_lower' in e['coefficients']:
                i = e['g_interval']
                out['intervals'].append(dict(design=design, g=e['coefficients']['g'], raw_g=1 - 1 / i['f'], f=i['f'], df1=i['df1'], df2=i['df2'],
                                             lower=i['lower'], upper=i['upper']))
            if design in ('p x i', 'p x (r:i)', 'i:p') and e['coefficients']:
                name = f'cut{len(out["cuts"])}.csv'
                data.to_csv(folder / name, index=False)
                both = G.analyze(data, design, {f: f for f in facets}, 'score')
                sizes = {f: 5 for f in facets if f != 'p'}
                for m in ('ANOVA', 'REML'):
                    t = G.phi_lambda(both, m, [48., 50., 53.], sizes)
                    out['cuts'].append(dict(file=name, design=design, estimator=m, facets=both['plan']['facets'], sizes=sizes,
                                            used=both['estimates'][m]['table'].used.to_dict(), cuts=t.cut.tolist(),
                                            value=t.phi_lambda.tolist(), mean=t['mean'].tolist()))
    (folder / 'extra.json').write_text(json.dumps(out, default=float).replace('NaN', 'null'))
    # packages: the engine is run on the same files that the R packages read
    packages = {}
    for design, key in (('p x i', 'pi'), ('p x i x r', 'pir'), ('p x (r:i)', 'pri'), ('i:p', 'ip')):
        for seed in range(9100, 9400):
            data = simulate(design, layout(design), seed, {})
            facets = G.DESIGNS[design]['facets']
            if G.analyze(data, design, {f: f for f in facets}, 'score', estimators=('ANOVA',))['estimates']['ANOVA']['table'].raw.min() > .05:
                break
        for child, parents in G.DESIGNS[design]['parents'].items():        # the packages need globally unique nested labels
            data = data.assign(**{child: G._codes(data, [child, *parents])})
        data.drop(columns='k').to_csv(folder / f'pkg_{key}.csv', index=False)
        packages[key] = (design, data)
    result = {}
    for key, (design, data) in packages.items():
        facets = G.DESIGNS[design]['facets']
        r = G.analyze(data, design, {f: f for f in facets}, 'score')
        result[key] = {m: dict(raw=e['table'].raw.to_dict(), g=e['coefficients']['g'], phi=e['coefficients']['phi']) for m, e in r['estimates'].items()}
        if design != 'i:p':
            from core.generalizability import analyze
            old = analyze(data.drop(columns='k'), design, {f: f for f in facets}, 'score')
            rounded = old['g'].iloc[0]
            result[key]['GeneralizIT'] = dict(raw=dict(zip(old['variance'].index, old['variance'].Variance.astype(float))),
                                              g=float(rounded['rho^2']), phi=float(rounded['phi^2']))
    (folder / 'packages.json').write_text(json.dumps(result, default=float))


def compare(folder, target=None):
    mine, ref = (json.loads((folder / f).read_text()) for f in ('extra.json', 'extra_reference.json'))
    pack, pref = (json.loads((folder / f).read_text()) for f in ('packages.json', 'packages_reference.json'))
    rows, problems = {}, []

    def go(group, output, a, b, scale, tol):
        row = rows.setdefault(f'{group} | {output}', dict(comparisons=0, failures=0, max_scaled=0.))
        a, b = np.atleast_1d(np.array(a, float)), np.atleast_1d(np.array(b, float))
        gap = np.abs(a - b) / scale
        row['comparisons'] += a.size
        row['max_scaled'] = max(row['max_scaled'], float(np.max(gap)) if np.isfinite(gap).all() else np.inf)
        if not np.all(gap <= tol):
            row['failures'] += int(np.sum(~(gap <= tol)))
            problems.append([group, output, a.tolist(), b.tolist()])
    tol = TOLERANCE['multivariate']
    for a, b in zip(mine['multivariate'], ref['multivariate'], strict=True):
        name = f"multivariate {a['design']} [{', '.join(a['independent']) or 'linked'}]"
        total = max(sum(max(np.array(m)[0, 0], 0) for m in a['raw'].values()), 1e-300)
        for t in a['raw']:
            go(name, 'covariance components', a['raw'][t], b['raw'][t], total, tol)
        for t in b['products']:
            go(name, 'mean products', a['products'][t], b['products'][t], np.abs(np.array(b['products'][t])).max(), tol)
        for key in ('universe', 'relative', 'absolute'):
            go(name, key + ' matrix', a[key], b[key], total, tol)
        if a['correlation'] is not None:
            go(name, 'universe-score correlations', a['correlation'], b['correlation'], 1, tol)
        elif b.get('correlation') is not None:
            # Keep the frozen numerical comparison, including inadmissible mv3.
            # The standardised entries are diagnostic only, never correlations for users.
            u = np.array(a['universe'])
            assert a['composite'] is None and not a['valid']['universe'] and np.linalg.eigvalsh(u)[0] < 0
            go(name, 'standardised entries (inadmissible)', u / np.sqrt(np.outer(u.diagonal(), u.diagonal())), b['correlation'], 1, tol)
        go(name, 'dimension coefficients', [v for v in a['g'] + a['phi'] if v is not None], [v for v in b['g'] + b['phi'] if v is not None], 1, tol)
        for key in ('universe', 'relative_error', 'absolute_error', 'g', 'phi'):
            if a['composite'] and key in a['composite']:
                go(name, 'composite ' + key, a['composite'][key], b['composite'][key], 1 if key in ('g', 'phi') else total, tol)
        if b.get('direct') is not None and not a['adjusted'] and a['composite'] and 'phi' in a['composite']:
            go(name, 'composite = univariate analysis of the composite score', [a['composite']['g'], a['composite']['phi']], b['direct'], 1, tol)
    for a, b in zip(mine['intervals'], ref['intervals'], strict=True):
        go(f"interval {a['design']}", 'exact limits for the G coefficient', [a['lower'], a['upper']], b, 1, TOLERANCE['intervals'])
    for a, b in zip(mine['cuts'], ref['cuts'], strict=True):
        go(f"phi(lambda) {a['design']} {a['estimator']}", 'cut-score coefficient', a['value'], b['value'], 1,
           tol if a['estimator'] == 'ANOVA' else TOLERANCE['reml_derived'])
    for key, r in pref.items():
        for package, values in r.items():
            m = 'REML' if package == 'gtheory' else 'ANOVA'
            scale = sum(pack[key][m]['raw'].values())
            t = TOLERANCE['package_comparison_reml' if m == 'REML' else 'package_comparison_anova']
            for c, v in values['raw'].items():
                go(f'R {package} {key}', 'components', pack[key][m]['raw'][c], v, scale, t)
            if values.get('g') is not None:
                go(f'R {package} {key}', 'coefficients', [pack[key][m]['g'], pack[key][m]['phi']], [values['g'], values['phi']], 1, t)
        g = pack[key].get('GeneralizIT')
        if g:                                      # the package reports four decimals
            scale = sum(pack[key]['ANOVA']['raw'].values())
            for a, b in zip(sorted(pack[key]['ANOVA']['raw'].values()), sorted(g['raw'].values()), strict=True):
                go(f'Python GeneralizIT {key}', 'components (4 decimals)', a, b, 1, 5.1e-5)
            go(f'Python GeneralizIT {key}', 'coefficients (4 decimals)', [pack[key]['ANOVA']['g'], pack[key]['ANOVA']['phi']], [g['g'], g['phi']], 1, 5.1e-5)
    for k, v in rows.items():
        print(f"{k:95s} n={v['comparisons']:4d} fail={v['failures']} max={v['max_scaled']:.3g}")
    print('problems', len(problems), problems[:6])
    if target:
        Path(target).write_text(json.dumps(dict(protocol='PROTOCOL.json', comparisons=sum(v['comparisons'] for v in rows.values()),
                                                failures=len(problems), versions=ref['versions'], explained=dict(
                                                    cause='gtheory 0.1.2 matches facet names inside the word Residual (grepl), so a facet column named i divides the residual twice',
                                                    engine={k: [v['REML']['g'], v['REML']['phi']] for k, v in pack.items()}, package_with_colliding_names=ref.get('collision')), summary=rows, problems=problems[:100]), ensure_ascii=False, indent=1) + '\n')
    return len(problems)


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        sys.exit(compare(Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None) > 0)
    generate(Path(sys.argv[1]))
