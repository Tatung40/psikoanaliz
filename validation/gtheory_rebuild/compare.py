"""Compare engine results with the R reference under PROTOCOL.json. Usage: compare.py CASE_DIR [EVIDENCE.json]"""
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / 'PROTOCOL.json').read_text())
TOLERANCE = PROTOCOL['tolerances']
DERIVED = ('universe', 'relative_error', 'absolute_error', 'relative_sem', 'absolute_sem', 'g', 'phi')


def main(folder, target=None):
    worst = collections.defaultdict(lambda: [0., 0., 0, 0, ''])   # scaled, absolute, comparisons, failures, case
    problems, cases = [], 0

    def check(case, estimator, output, engine, reference, scale, tolerance):
        cell = worst[case['design'], estimator, output]
        if engine is None and reference is None:
            return
        if engine is None or reference is None or not math.isfinite(engine) or not math.isfinite(reference):
            cell[3] += 1
            problems.append([case['id'], case['design'], case['kind'], estimator, output, engine, reference, None])
            return
        absolute = abs(engine - reference)
        scaled = absolute / scale if scale > 0 else absolute
        cell[2] += 1
        if scaled > cell[0]:
            cell[0], cell[4] = scaled, f"{case['id']}:{case['kind']}"
        cell[1] = max(cell[1], absolute)
        if scaled > tolerance:
            cell[3] += 1
            problems.append([case['id'], case['design'], case['kind'], estimator, output, engine, reference, scaled])

    explained = []
    seen, repeated = collections.defaultdict(set), set()
    for path in sorted(folder.glob('*.json'), key=lambda p: int(p.stem)):
        case = json.loads(path.read_text())
        seen[case['design']].add(case['kind'])
        if case['replicated']:
            repeated.add(case['design'])
        reference = path.with_suffix('.ref')
        if not reference.exists():
            problems.append([case['id'], case['design'], case['kind'], '', 'no reference', None, None, None])
            continue
        ref, cases = json.loads(reference.read_text()), cases + 1
        for name, tag in (('ANOVA', 'anova'), ('REML', 'reml')):
            e, r = case['estimates'].get(name), ref[name]
            if e is None:
                problems.append([case['id'], case['design'], case['kind'], name, 'refused', None, None, None])
                continue
            total = sum(max(v, 0) for v in e['raw'].values())
            go = lambda output, a, b, scale, tol: check(case, name, output, a, b, scale, tol)
            if name == 'ANOVA':
                rows = {('residual' if k == case['residual'] else k): v for k, v in e['anova'].items() if k != 'total'}
                back = {('residual' if k == case['residual'] else k): k for k in e['anova']}
                largest = max(v['ms'] for v in rows.values())
                for k, v in rows.items():
                    key = back[k]
                    go('SS', v['ss'], r['ss'][key], r['total'], TOLERANCE['ss_ms_df'])
                    go('df', v['df'], r['df'][key], max(1, r['df'][key]), TOLERANCE['ss_ms_df'])
                    go('MS', v['ms'], r['ms'][key], largest, TOLERANCE['ss_ms_df'])
                    if 'lm_ss' in r and (case['balanced'] or e['method'] == 'henderson3'):
                        go('SS vs anova(lm)', v['ss'], r['lm_ss'].get(key), r['total'], TOLERANCE['ss_ms_df'])
                        go('df vs anova(lm)', v['df'], r['lm_df'].get(key), 1, TOLERANCE['ss_ms_df'])
                    for component, value in e['ems'][key].items():
                        go('EMS', value, r['ems'][key][component], max(1, abs(r['ems'][key][component])), TOLERANCE['ems'])
                for k, v in e['raw'].items():
                    go('components', v, r['raw'][k], total, TOLERANCE['anova_components'])
                    go('SE', e['se'][k], r['se'][k], r['se'][k], TOLERANCE['anova_standard_errors'])
                    if e['lower'][k] is not None:
                        go('CI', e['lower'][k], r['lower'][k], r['lower'][k], TOLERANCE['intervals'])
                        go('CI', e['upper'][k], r['upper'][k], r['upper'][k], TOLERANCE['intervals'])
                vca = r.get('vca') or {}
                for k, v in (vca.get('raw') or {}).items():
                    if k in e['raw']:
                        go('components vs VCA', e['raw'][k], v, total, TOLERANCE['package_comparison_anova'])
                if not case['balanced'] and all(v >= 0 for v in e['raw'].values()):
                    for k, v in (vca.get('se') or {}).items():
                        go('SE vs VCA', e['se'][k], v, v, TOLERANCE['package_comparison_anova'])
            else:
                for k, v in e['raw'].items():
                    go('components', v, r['raw'][k], total, TOLERANCE['reml_components'])
                    before = len(problems)
                    go('components vs lme4', v, r['lme4'][k], total, TOLERANCE['package_comparison_reml'])
                    # Traced, not tolerated: the failure stays counted in the matrix and is listed with its cause.
                    if len(problems) > before and e['loglik'] > r['loglik'] and abs(v - r['raw'][k]) <= TOLERANCE['reml_components'] * total:
                        explained.append(dict(case=problems.pop(), engine_loglik=e['loglik'], lme4_loglik=r['loglik'], base_r_newton=r['raw'][k],
                                              cause='the separate lme4 fit stopped below the restricted maximum; the engine and the base R Newton solver agree'))
                    if e['se'][k] is not None and k in r['se']:
                        go('SE', e['se'][k], r['se'][k], r['se'][k], TOLERANCE['reml_standard_errors_relative'])
                go('log-likelihood vs lme4', e['loglik'], r['loglik'], 1, TOLERANCE['reml_derived'])
                if e['mean'] is not None:
                    go('mean', e['mean'], r['mean'], math.sqrt(total), TOLERANCE['reml_derived'])
                    go('mean variance', e['mean_variance'], r['mean_variance'], r['mean_variance'], TOLERANCE['reml_standard_errors_relative'])
                anova = case['estimates'].get('ANOVA')
                if case['balanced'] and anova and min(anova['raw'].values()) > 0:
                    for k, v in e['raw'].items():
                        go('REML = ANOVA (balanced)', v, anova['raw'][k], total,
                           TOLERANCE['balanced_anova_equals_reml_when_all_components_positive'])
            derived, tol = r['derived'], TOLERANCE['derived_from_components']
            for k, v in e['percent'].items():
                go('percent', v / 100, derived['percent'][k] / 100, 1, tol)
            if e['coefficients'] is None:
                go('undefined coefficients', 0. if e['reason'] else None, 0. if derived['base']['universe'] <= 1e-12 * total else None, 1, 0)
                continue
            for part, mine in (('base', e['coefficients']), ('alternative', e['alternative'])):
                for output in DERIVED:
                    scale = 1 if output in ('g', 'phi') else math.sqrt(total) if output.endswith('sem') else total
                    # below round-off of the total variance an error variance (and its square root) is zero
                    go(output, mine[output], derived[part][output], scale, 1e-7 if output.endswith('sem') and mine[output] == 0 else tol)
            best, same = derived['optimum'], e['optimum']
            clean = lambda v: v if v else None
            listed = lambda v: sorted([x if isinstance(x, list) else [x] for x in (v or [])])
            one = lambda v: clean([v] if isinstance(v, int) else v)
            for key in ('cheapest', 'budget'):
                go('optimum', 0., 0. if one(best.get(key)) == one(same[key]) else 1., 1, 0)
            go('optimum', 0., 0. if listed(best.get('minimal')) == listed(same['minimal']) else 1., 1, 0)
    # The run is complete only when every design of the protocol has every kind of data set.
    for design in PROTOCOL['designs']:
        needed = {'regular', 'negative', 'unbalanced', 'scale-large', 'scale-small', 'shift'}
        problems += [[None, design, kind, '', 'missing case', None, None, None] for kind in sorted(needed - seen[design])]
        if not {'replicated'} & seen[design] and design not in repeated:
            problems.append([None, design, 'replicated', '', 'missing case', None, None, None])
    rows = [dict(design=d, estimator=m, output=o, comparisons=v[2], failures=v[3], max_scaled=v[0], max_absolute=v[1], worst_case=v[4])
            for (d, m, o), v in worst.items()]
    summary = {}
    for row in rows:
        cell = summary.setdefault(f"{row['estimator']} | {row['output']}", dict(comparisons=0, failures=0, max_scaled=0.))
        cell['comparisons'] += row['comparisons']
        cell['failures'] += row['failures']
        cell['max_scaled'] = max(cell['max_scaled'], row['max_scaled'])
    engine = hashlib.sha256((HERE.parents[1] / 'core/gtheory.py').read_bytes()).hexdigest()
    report = dict(protocol='PROTOCOL.json', engine_sha256=engine, cases=cases, comparisons=sum(r['comparisons'] for r in rows),
                  failures=len(problems) + len(explained), unexplained=len(problems), explained=explained, versions=(folder / 'versions.txt').read_text().split('\n')[:3] if (folder / 'versions.txt').exists() else [],
                  summary=summary, problems=problems[:200], matrix=rows)
    if target:
        Path(target).write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    for k, v in sorted(summary.items()):
        print(f"{k:42s} n={v['comparisons']:6d} fail={v['failures']:4d} max={v['max_scaled']:.3g}")
    print('cases', cases, 'comparisons', report['comparisons'], 'problems', len(problems), 'traced disagreements', len(explained))
    for p in explained:
        print(p)
    for p in problems[:25]:
        print(p)
    return len(problems)


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None) > 0)
