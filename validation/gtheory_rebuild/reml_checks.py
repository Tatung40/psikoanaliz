"""REML with the pinned R packages: engine, downloaded R code and page. Run explicitly by the G-theory workflow:
pytest validation/gtheory_rebuild/reml_checks.py. A missing R or lme4 is a failure here, not a skip."""
import re
import subprocess

import numpy as np
import pandas as pd
import pytest

from core import gtheory as G
from tests.test_generalizability_ui import app
from tests.test_gtheory_engine import available, data, fit


@pytest.fixture(scope='module', autouse=True)
def pinned_r():
    assert available(), 'lme4 2.1-0 and jsonlite are required'


def test_reml_equals_anova_for_balanced_data_with_positive_components():
    for design, seed in (('p x i', 3), ('p x (r:i)', 2)):
        for seed in range(seed, seed + 50):
            d = data(design, seed, {'p': 12})
            if (fit(d, design)['estimates']['ANOVA']['table'].raw > 0).all():
                break
        r = fit(d, design, (G.ANOVA, G.REML))
        a, b = (r['estimates'][k]['table'].raw for k in (G.ANOVA, G.REML))
        np.testing.assert_allclose(b, a, atol=1e-4 * a.sum())


def test_reml_boundary_and_a_fit_that_stopped_short_of_the_maximum(monkeypatch):
    for seed in range(100):
        d = data('p x i x r', seed, {'p': 8})
        raw = fit(d, 'p x i x r')['estimates']['ANOVA']['table'].raw
        if raw.min() < -.02 * raw.abs().sum() and raw['p'] > 0:
            break
    e = fit(d, 'p x i x r', (G.REML,))['estimates'][G.REML]
    assert e['diagnostics']['boundary'] and (e['table'].raw >= 0).all()
    original = pd.read_csv

    def shifted(path, *a, **k):
        table = original(path, *a, **k)
        return table.assign(Variance=table.Variance * 1.6) if str(path).endswith('variance.csv') else table
    monkeypatch.setattr(G.pd, 'read_csv', shifted)
    again = fit(d, 'p x i x r', (G.REML,))['estimates'][G.REML]              # the same maximum, reached by scoring
    assert again['diagnostics']['scoring_steps'] > 0 and e['diagnostics']['scoring_steps'] == 0
    np.testing.assert_allclose(again['table'].raw, e['table'].raw, atol=1e-4 * e['table'].raw.sum())
    monkeypatch.setattr(G, '_finish', lambda prep, plan, values: (values, G._restricted_state(prep, plan, values), 0))
    with pytest.raises(G.GTheoryError, match='optimumluk'):                  # and never accepted without it
        fit(d, 'p x i x r', (G.REML,))


@pytest.mark.parametrize('design,fixed', [('p x (r:i)', ()), ('p x i x r', ('i',))])
def test_downloaded_r_code_reproduces_the_results(design, fixed, tmp_path):
    """The script holds its data and compares its own results with the reported ones."""
    from reports import gtheory_outputs as O
    d = data(design, 6, {'p': 9})
    d = d[np.random.default_rng(3).random(len(d)) > .07].reset_index(drop=True)
    facets = {f: f for f in 'pir'}
    result = G.analyze(d, design, facets, 'score', fixed=fixed, moment_method=G.HENDERSON3 if fixed else G.HENDERSON1)
    assert set(result['estimates']) == {G.ANOVA, G.REML}, result['refused']
    path = tmp_path / 'analysis.R'
    path.write_text(O.r_script(result, d, facets, 'score', {}, 'en'), encoding='utf-8')
    done = subprocess.run(['Rscript', str(path)], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-800:]
    difference = float(re.findall(r'[-+.\de]+', done.stdout.strip().splitlines()[-1])[-1])
    assert difference < 1e-4


def test_reml_on_the_page():
    at = app(estimators=(G.ANOVA, G.REML))
    result = at.session_state['gt_result']
    a, r = (result['estimates'][k]['table'].raw for k in (G.ANOVA, G.REML))
    assert (a > 0).all() and not result['refused']
    np.testing.assert_allclose(r, a, atol=1e-4 * a.sum())
    assert result['estimates'][G.REML]['diagnostics']['versions']['lme4_DESCRIPTION'] == '2.1-0'
