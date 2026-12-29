"""G-theory page: missing R, cost-constrained decision study and covariance-only multivariate REML."""
import numpy as np
from streamlit.testing.v1 import AppTest

from core import gtheory as G
from tests.test_generalizability_ui import FILES, PAGE, ROOT, app, keys
from tests.test_gtheory_engine import data


def test_missing_r_keeps_the_anova_results_and_says_why(monkeypatch):
    monkeypatch.setattr(G.shutil, 'which', lambda name: None)
    at = app(estimators=(G.ANOVA, G.REML))
    assert list(at.session_state['gt_result']['estimates']) == [G.ANOVA]
    assert any('R bulunamadı' in w.value for w in at.warning)
    at.multiselect(key='gt_estimators').set_value([G.REML]).run()
    at.button(key='gt_run').click().run()
    assert not at.exception and 'R bulunamadı' in at.error[0].value
    assert 'gt_result' not in at.session_state and not keys(at) & FILES


def test_multivariate_reml_is_covariance_only_and_exports_are_invalidated():
    # Same 62 rows as inputs('sparse'), without importing a Unix-only CPU meter.
    import pandas as pd
    frame = pd.read_csv(ROOT / 'validation/gtheory_advanced/examples/multivariate.csv')
    keys_to_remove = {(0, 0, 'A'), (1, 3, 'B')}
    frame = frame[[tuple(row) not in keys_to_remove for row in frame[['Person','Item','Dimension']].values]].copy()
    assert len(frame) == 62
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120)
    for key, value in dict(raw_df=frame, nav_page=PAGE, gt_mv_estimator='mv_reml').items():
        at.session_state[key] = value
    at.run()
    at.radio(key='gt_format').set_value(next(o for o in at.radio(key='gt_format').options if 'değişkenli' in o)).run()
    at.radio(key='gt_mv_estimator').set_value('mv_reml').run()
    at.button(key='gt_mv_run').click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    raw = at.session_state['gt_mv_result']['raw']
    np.testing.assert_allclose(raw['matrices']['universe'], [[39.753855990283334, 20.85833211476104], [20.85833211476104, 30.000900605675916]], rtol=1e-8, atol=1e-8)
    assert {'gt_mv_xlsx', 'gt_mv_zip', 'academic_word', 'repro_py', 'repro_zip'} <= keys(at)
    assert not any('Eρ²' in map(str, t.value.columns) for t in at.dataframe)
    changed = frame.copy(); changed.loc[changed.index[0], 'Score'] += .1
    at.session_state['raw_df'] = changed
    at.run()
    assert not at.exception and 'gt_mv_result' not in at.session_state
    assert not keys(at) & {'gt_mv_xlsx', 'gt_mv_zip', 'academic_word', 'repro_py', 'repro_zip'}


def test_cost_constrained_design_follows_the_cost_settings():
    at = app(data('p x i x r', 11, {'p': 15}).drop(columns='k'), 'p x i x r')
    result = at.session_state['gt_result']
    at.number_input(key='gt_target').set_value(.6).run()
    before = {'i': at.text_input(key='gt_d_p x i x r_i').value, 'r': at.text_input(key='gt_d_p x i x r_r').value}
    grid = {f: [int(v) for v in t.split(',')] for f, t in before.items()}
    at.number_input(key='gt_cost_r').set_value(500.).run()
    assert not at.exception and not at.error and at.session_state['gt_result'] is result
    persons = int(at.number_input(key='gt_cost_persons').value)
    each = float(at.number_input(key='gt_cost_observation').value)
    levels = {'r': 500., 'i': float(at.number_input(key='gt_cost_i').value)}
    best = G.optimize(result, G.ANOVA, grid, target=.6, persons=persons, observation_cost=each, level_costs=levels)['minimal']
    shown = next(t.value for t in at.dataframe if 'Toplam maliyet' in t.value)
    values = [float(str(v).replace(' ', '')) for v in shown['Toplam maliyet']]
    np.testing.assert_allclose(sorted(values), sorted(best.cost), rtol=1e-3)
