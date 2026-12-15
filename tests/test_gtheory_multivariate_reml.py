import numpy as np, pandas as pd
from core.gtheory_multivariate_reml import fit, subscore_value


def _data(P=30, I=6, seed=1):
    r = np.random.default_rng(seed); p = r.multivariate_normal([0, 0], [[1, .5], [.5, .8]], P); i = r.multivariate_normal([0, 0], [[.3, .1], [.1, .2]], I)
    return pd.DataFrame([(a, b, k, p[a, k] + i[b, k] + e[k]) for a in range(P) for b in range(I)
                         for e in [r.multivariate_normal([0, 0], [[1, .3], [.3, 1.2]])] for k in range(2)], columns=['p', 'i', 'd', 'y'])


def test_balanced_interior_reml_equals_matrix_mom():
    df = _data(); r = fit(df, 'p', 'i', 'd', 'y')
    y = df.pivot_table(index=['p', 'i'], columns='d', values='y').to_numpy().reshape(30, 6, 2)
    n, j, _ = y.shape; m = y.mean(axis=(0, 1)); pm = y.mean(1) - m
    e = (y - y.mean(1)[:, None] - y.mean(0)[None] + m).reshape(-1, 2); ms_e = e.T @ e / ((n - 1) * (j - 1))
    assert r['status'] == 'INTERIOR REML'
    assert np.allclose(r['universe'], (j * pm.T @ pm / (n - 1) - ms_e) / j, atol=1e-6) and np.allclose(r['residual'], ms_e, atol=1e-6)


def test_subscore_value_matches_explicit_covariance():
    Sp = np.array([[1, .5], [.5, .8]]); Se = np.array([[1, .3], [.3, 1.2]]); n = 7; w = np.array([1., 2.])
    V = np.kron(np.ones((n, n)), Sp) + np.kron(np.eye(n), Se); A = np.kron(np.ones((1, n)) / n, np.eye(2)); C = A @ V @ A.T
    out = subscore_value(Sp, Se, n, w)
    assert np.allclose(out.PRMSE_s, np.diag(Sp) / np.diag(C)) and np.allclose(out.PRMSE_x, (Sp @ w) ** 2 / (np.diag(Sp) * (w @ C @ w)))


def _app(frame):
    from streamlit.testing.v1 import AppTest
    from tests.test_generalizability_ui import ROOT, PAGE
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120)
    at.session_state['raw_df'] = frame; at.session_state['nav_page'] = PAGE; at.run()
    at.radio(key='gt_format').set_value('Çok değişkenli (uzun)').run()
    at.checkbox(key='gt_mv_enable').set_value(True).run()
    at.checkbox(key='gt_mvi_enable').set_value(True).run()
    return at


def test_ui_interior_results_exports_reproducibility_and_stale_invalidation():
    frame = _data().rename(columns={'p': 'Person', 'i': 'Item', 'd': 'Dimension', 'y': 'Score'})
    at = _app(frame); at.button(key='gt_mvi_run').click().run()
    assert not at.exception and not at.error and 'gt_mvi_result' in at.session_state
    keys = {b.key for b in at.get('download_button')}
    assert {'gt_mvi_xlsx', 'gt_mvi_zip', 'academic_word', 'repro_py', 'repro_zip'} <= keys
    assert set(at.session_state['gt_mvi_result']['value'].columns) == {'PRMSE_s', 'PRMSE_x', 'VAR', 'value_added'}
    changed = at.session_state['raw_df'].copy(); changed.loc[0, 'Score'] += .1
    at.session_state['raw_df'] = changed; at.run()
    assert not at.exception and 'gt_mvi_result' not in at.session_state
    assert not {b.key for b in at.get('download_button')} & {'gt_mvi_xlsx', 'gt_mvi_zip'}


def test_ui_boundary_case_is_refused_without_results_or_exports():
    from pathlib import Path
    df = pd.read_csv(Path(__file__).resolve().parents[1] / 'validation/gtheory_mvreml/F2.csv')
    sub = df[df.person.isin(sorted(df.person.unique())[:18]) & df.item.isin(sorted(df.item.unique())[:6])]
    at = _app(sub.rename(columns={'person': 'Person', 'item': 'Item', 'dim': 'Dimension', 'y': 'Score'}).reset_index(drop=True))
    at.button(key='gt_mvi_run').click().run()
    assert not at.exception and at.error and 'gt_mvi_result' not in at.session_state
    assert not {b.key for b in at.get('download_button')} & {'gt_mvi_xlsx', 'gt_mvi_zip'}
