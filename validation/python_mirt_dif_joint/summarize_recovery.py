"""Cross-evaluate the preregistered completions, without running any optimizer."""
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from validation.python_mirt_dif_joint.common import P
from validation.python_mirt_dif_joint.recovery import Likelihood, diagnostics


_R_461_BUILD_STRINGS = {
    'R version 4.6.1 (2026-06-24)',
    'R version 4.6.1 (2026-06-24 ucrt)',
}


def _assert_reference_runtime(path):
    """Accept the exact registered R release on its Linux or Windows build."""
    lines = Path(path).read_text().splitlines()
    if len(lines) < 2 or lines[0] not in _R_461_BUILD_STRINGS or lines[1] != 'mirt 1.48':
        raise AssertionError('Exact R 4.6.1 / mirt 1.48 reference runtime required')


def main(source, output):
    source, output = Path(source), Path(output)
    fits = pd.read_csv(source/'python_fits.csv', keep_default_na=False)
    baseline = pd.read_csv(source/'common_fits.csv')
    recovery = json.loads((output/'recovery.json').read_text())
    cross = json.loads((output/'r_cross_start.json').read_text())
    assert len(cross)==2 and {r['row'] for r in cross}=={47,107}
    _assert_reference_runtime(output/'r_cross_versions.txt')
    result = dict(inference=False, all_model_release=False, preserved_statuses=699,
                  runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                               python_mirt=importlib.metadata.version('mirt')), cross_starts=[])
    for record in cross:
        if 'error' in record:
            result['cross_starts'].append(record); continue
        k = record['row']; row = fits.iloc[k]
        frame = pd.read_csv(source/f'data_{row.Fixture}.csv')
        best = max((r for r in recovery['completions'] if r['row']==k and r['gh61']['feasible']), key=lambda r:r['gh61']['loglik'])
        f = Likelihood(row, record['coefficients'], frame, 'r', 'r')
        own = f(f.x)[0]; mapping = abs(own-record['loglik'])
        checks = {}
        for scheme in ('python','exact'):
            rf = Likelihood(row, record['coefficients'], frame, 'r', scheme)
            checks[scheme] = diagnostics(rf, rf.x, True)
        mean_error = max(abs(best['coefficients'][g]['mean']-record['coefficients'][g]['mean']) for g in f.scope)
        var_error = max(abs(best['coefficients'][g]['var']-record['coefficients'][g]['var']) for g in f.scope)
        error = abs(best['gh201']['loglik']-checks['exact']['loglik'])
        checks_ok = (mapping<=P['v2']['mapping_abs'] and error<=P['limits']['loglik_abs'] and
                     max(mean_error,var_error)<=P['limits']['latent_abs'] and record['parameters']==int(row.Parameters) and
                     record['converged'] and best['gh61']['regular'] and best['gh201']['regular'] and
                     checks['python']['regular'] and checks['exact']['regular'])
        result['cross_starts'].append(dict(row=k, model=row.Model, selected_python_start=best['start'],
                    native_r_converged=record['converged'], mapping_error=mapping,
                    original_common_r_minus_python=float(baseline.loc[k,'exact_r_minus_python']),
                    common_loglik_abs=error, mean_abs=mean_error, variance_abs=var_error,
                    python_gh61=best['gh61'], python_gh201=best['gh201'], r_on_gh61=checks['python'], r_on_gh201=checks['exact'],
                    selected_fit_checks_pass=bool(checks_ok),
                    limitation='Selected fit only; no whole-model LR/p/Holm release or boundary inference'))
    result['nrm'] = [dict(row=r['row'], root_solver_success=r['solver_success'], gh61=r['gh61'], gh201=r['gh201'],
                          rejected=not r['gh61']['feasible'],
                          root_minus_archived_r_common=float(r['gh201']['loglik']-baseline.loc[r['row'],'exact_r']))
                     for r in recovery['completions'] if r['model']=='NRM']
    result['baseline_diagnostics'] = {
        model:{engine:dict(fits=len(records), outside_python_box=sum(not r['feasible'] for r in records),
                          max_projected_score_per_person=max(r['kkt_per_person'] for r in records))
               for engine in ('python','r')
               if (records:=[r for r in recovery['baseline'] if r['model']==model and r['engine']==engine])}
        for model in ('3PL','4PL')}
    code = Path(__file__).parent
    result['source_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code.iterdir()
                               if p.is_file() and (p.suffix in ('.py','.R') or p.name.endswith('PROTOCOL.json'))}
    result['provenance_note'] = ('Hashes identify final reproducible validation sources. Optimizer procedures were preregistered before execution. '
                                 'Infeasible-root diagnostics were corrected without rerunning an optimizer.')
    result['r_source_archive_sha256'] = hashlib.sha256((source.parent/'mirt_1.48.tar.gz').read_bytes()).hexdigest() if (source.parent/'mirt_1.48.tar.gz').exists() else None
    (output/'recovery_summary.json').write_text(json.dumps(result,indent=1,allow_nan=False))
    for r in result['cross_starts']:
        print({k:v for k,v in r.items() if not isinstance(v,dict)})
    return result


if __name__=='__main__':main(*sys.argv[1:])
