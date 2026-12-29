"""Deterministic validation cases and the engine's results. Usage: cases.py OUTPUT_DIR [PART OF_PARTS]"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from core import gtheory as G

SIZE = {'p': 10, 'i': 4, 'r': 3, 'o': 3}
FIXED = {'p x i x r': 'i', 'p x (r:i)': 'i', 'p x (i:r)': 'r', '(r:p) x i': 'i', '(i:p) x r': 'r', '(p:i) x r': 'i',
         '(p:r) x i': 'r', 'p x i x r x o': 'o', 'p x (r:i) x o': 'o', 'p x (i:r) x o': 'o', 'p x (r:(i x o))': 'o',
         'p x (r:i:o)': 'o', 'p:i:r': 'r', 'p:r:i': 'i'}


def layout(design, replicates=1, unequal=False, missing=0., seed=0):
    plan = G.design_plan(design)
    facets = plan['facets']
    n = {**SIZE, 'p': 6 if plan['strata'] else SIZE['p']}
    if len(facets) == 4:
        n.update(i=3, o=2, p=8)
    data = pd.DataFrame(list(itertools.product(*[range(n[f]) for f in facets], range(replicates))), columns=[*facets, 'k'])
    if unequal:
        for child in plan['parents']:
            above = [f for f in facets if f in plan['closure'][child] and f != child]
            data = data[~((data[child] == n[child] - 1) & (G._codes(data, above) % 2 == 1))].reset_index(drop=True)
    if missing:
        data = data[np.random.default_rng(seed + 991).random(len(data)) > missing].reset_index(drop=True)
    return data


def simulate(design, data, seed, components, error=1.):
    rng, plan = np.random.default_rng(seed), G.design_plan(design, replicated=bool(data.k.max()))
    y = np.full(len(data), 50.)
    for term in plan['random_terms']:
        code = G._codes(data, term.split(':'))
        y += np.sqrt(components.get(term, 3. if term == ':'.join(f for f in plan['facets'] if f in plan['closure']['p']) else .5)) * rng.normal(size=code.max() + 1)[code]
    return data.assign(score=y + np.sqrt(error) * rng.normal(size=len(data)))


def plan_order(design):
    return G.design_plan(design)['facets']


def cases():
    for number, (design, spec) in enumerate(G.DESIGNS.items()):
        rep, seed = 2 if spec['replicated'] else 1, 1000 * (number + 1)
        columns = {f: f for f in spec['facets']}
        fit = lambda d, **k: G.analyze(d, design, columns, 'score', estimators=('ANOVA',), **k)
        base = layout(design, rep)
        strong = {'p': 3.}

        def search(want, components, error, first=0, **k):
            for step in range(first, first + 10_000):
                d = simulate(design, base, seed + step, components, error)
                raw = fit(d, **k)['estimates']['ANOVA']['table'].raw
                if want(raw):
                    return d
            raise RuntimeError(design)
        # 5882: first seed of the fully crossed four-facet design with sixteen clearly positive estimates
        regular = search(lambda v: v.min() > .02 * v.sum(), strong, 1., 5882 if design == 'p x i x r x o' else 0)
        yield design, 'regular', regular, {}
        weak = dict.fromkeys(G.design_plan(design)['random_terms'], .02)
        person = ':'.join(f for f in plan_order(design) if f in G.design_plan(design)['closure']['p'])
        yield design, 'negative', search(lambda v: v.min() < 0 and (v[person] > 0 or len(v) == 2),
                                         {**weak, person: .02 if len(spec['facets']) == 2 and spec['parents'] else 1.}, 2.), {}
        ragged = layout(design, rep, True, .08, seed)
        d = simulate(design, ragged, seed + 7, strong)
        yield design, 'unbalanced', d, dict(moment_method='henderson1')
        yield design, 'unbalanced', d, dict(moment_method='henderson3')
        if not spec['replicated']:
            d = simulate(design, layout(design, 2), seed + 11, strong)
            yield design, 'replicated', d, dict(replicated=True)
        if design in FIXED:
            f = FIXED[design]
            yield design, 'fixed', regular, dict(fixed=(f,))
            yield design, 'fixed-unbalanced', simulate(design, ragged, seed + 13, strong), dict(fixed=(f,), moment_method='henderson3')
        if G.design_plan(design)['strata']:
            yield design, 'across', regular, dict(scope='across')
        for name, factor, shift in (('scale-large', 1e6, 0.), ('scale-small', 1e-6, 0.), ('shift', 1., 1e6)):
            yield design, name, regular.assign(score=regular.score * factor + shift), {}
    # A fixed facet in the remaining designs that allow one
    for number, (design, f) in enumerate((('r:(p x i)', 'i'), ('p:(i x r)', 'i'), ('p x i', 'i'), ('p x r', 'r'))):
        options = dict(fixed=(f,), replicated=design != 'r:(p x i)')
        rep = 2 if options['replicated'] else 1
        yield design, 'fixed', simulate(design, layout(design, rep), 90_000 + number, {'p': 3.}), options
        yield design, 'fixed-unbalanced', simulate(design, layout(design, rep, ':' in design, .08, 90_100 + number), 90_200 + number,
                                                   {'p': 3.}), dict(options, moment_method='henderson3')


def record(number, design, kind, data, options, folder):
    facets = G.DESIGNS[design]['facets']
    result = G.analyze(data, design, {f: f for f in facets}, 'score', **options)
    plan = result['plan']
    free = G.decision_facets(plan)
    alternative = {**result['sizes'], **{f: result['sizes'][f] + 1 + n for n, f in enumerate(free)}}
    grid = {f: [1, 2, 3] if len(free) > 2 else [1, 2, 4, 6] for f in free}
    out = dict(id=number, design=design, kind=kind, facets=plan['facets'], parents=plan['parents'], fixed=plan['fixed'],
               replicated=plan['replicated'], scope=result['scope'], closure={k: list(v) for k, v in plan['closure'].items()},
               residual=plan['residual'], random=plan['random_terms'], fixed_terms=plan['fixed_terms'],
               balanced=result['balanced'], method=options.get('moment_method'), sizes=result['sizes'], alternative=alternative,
               grid=grid, refused=result['refused'], estimates={})
    for name, e in result['estimates'].items():
        table = e['table']
        item = dict(raw=table.raw.to_dict(), used=table.used.to_dict(), percent=table.percent.to_dict(),
                    se=table.se.to_dict() if 'se' in table else None, reason=e['reason'], coefficients=e['coefficients'])
        if name == 'ANOVA':
            item.update(anova=e['anova'].drop(columns=['source', 'ems']).to_dict('index'), ems=e['ems'].to_dict('index'),
                        lower=table.lower.to_dict() if 'lower' in table else None,
                        upper=table.upper.to_dict() if 'upper' in table else None, method=e['method'])
        else:
            item.update(newton=e['diagnostics']['newton_decrement'], boundary=e['diagnostics']['boundary'],
                        mean=e['diagnostics']['mean'], mean_variance=e['diagnostics']['mean_variance'],
                        loglik=e['diagnostics']['loglik'], scoring_steps=e['diagnostics']['scoring_steps'])
        if e['coefficients']:
            item['alternative'] = G.coefficients(table.used, plan, alternative, result['scope'])
            best = G.optimize(result, name, grid, target=.7, budget=400., persons=20, observation_cost=1.,
                              level_costs={f: 5. for f in free if f != 'rep'})
            pick = lambda t: None if t is None or not len(t) else [int(t[f].iloc[0]) for f in free]
            item['optimum'] = dict(cheapest=pick(best['cheapest']), budget=pick(best['within_budget']),
                                   minimal=sorted(best['minimal'][free].values.tolist()))
        out['estimates'][name] = item
    data.drop(columns='k').to_csv(folder / f'{number}.csv', index=False)
    (folder / f'{number}.json').write_text(json.dumps(out, default=float).replace('NaN', 'null'))


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    part, parts = (int(v) for v in sys.argv[2:4]) if len(sys.argv) > 2 else (0, 1)
    for number, case in enumerate(cases()):
        if number % parts == part:
            record(number, *case, folder)
