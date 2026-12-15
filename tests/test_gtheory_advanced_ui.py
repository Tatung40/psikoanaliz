import io
import zipfile

import pandas as pd
import numpy as np
from docx import Document
from streamlit.testing.v1 import AppTest

from core import generalizability_advanced as ga
from tests.test_generalizability_ui import app, PAGE, ROOT, fake_r


def test_canonical_reml_has_no_engine_choice_and_missing_r_fails_closed(monkeypatch, fake_r):
    at=app()
    assert not any(x.key=='gt_engine'for x in at.selectbox)
    assert at.session_state['gt_result']['settings']['engine']=='R lme4 REML'
    monkeypatch.setattr(ga.shutil,'which',lambda _:None)
    changed=at.session_state['raw_df'].copy();changed.loc[0,'score']+=.1
    at.session_state['raw_df']=changed;at.run()
    assert not at.exception and 'gt_result'not in at.session_state and not at.get('download_button')
    at.button(key='gt_run').click().run()
    assert not at.exception and at.error and 'Rscript'in at.error[0].value
    assert 'gt_result'not in at.session_state and not at.get('download_button')


def test_actual_multivariate_word_python_exports_and_stale_data():
    from validation.recovery42_reml.readiness.integration_support import inputs
    data,_,_=inputs('sparse')
    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60)
    at.session_state['raw_df']=data
    at.session_state['nav_page']=PAGE
    at.session_state['gt_format']='Çok değişkenli (uzun)'
    at.run()
    at.button(key='gt_mv_run').click().run()
    assert not at.exception and not at.error
    assert 'gt_mv_result'in at.session_state
    assert not any(x.key=='gt_mv_reml_enable'for x in at.checkbox)
    raw=at.session_state['gt_mv_result']['raw']
    assert raw['settings']['engine']=='crossed multivariate REML'
    np.testing.assert_allclose(raw['matrices']['universe'],
        [[39.753855990283334,20.85833211476104],[20.85833211476104,30.000900605675916]],rtol=1e-8,atol=1e-8)
    assert {'gt_mv_xlsx','gt_mv_zip','academic_word','repro_py','repro_zip'}<={b.key for b in at.get('download_button')}
    history=at.session_state['_academic_history'][PAGE]
    doc=Document(io.BytesIO(history['docx']))
    assert doc.tables and any('kovaryans'in p.text.lower()or 'covariance'in p.text.lower()for p in doc.paragraphs)
    before=at.session_state['gt_mv_result']
    at.radio(key='_presentation_locale_control').set_value('en').run()
    assert at.session_state['_presentation_locale']=='en'
    assert not at.exception and not at.error and at.session_state['gt_mv_result']is before
    at.radio(key='_presentation_locale_control').set_value('tr').run()
    assert at.session_state['_presentation_locale']=='tr'
    assert not at.exception and not at.error and at.session_state['gt_mv_result']is before
    changed=data.copy();changed.loc[changed.index[0],'Score']+=.1
    at.session_state['raw_df']=changed;at.run()
    assert not at.exception and 'gt_mv_result'not in at.session_state
    assert not {b.key for b in at.get('download_button')}&{'gt_mv_xlsx','gt_mv_zip','academic_word','repro_py','repro_zip'}


def test_d_optimization_downloads_and_settings_invalidation(fake_r):
    at=app()
    at.button(key='gt_search_run').click().run()
    assert not at.exception and not at.error
    assert {'gt_optimization_xlsx','gt_optimization_zip'}<={b.key for b in at.get('download_button')}
    at.number_input(key='gt_search_cost').set_value(2.).run()
    assert not at.exception and 'gt_search_result' not in at.session_state
    assert not {b.key for b in at.get('download_button')}&{'gt_optimization_xlsx','gt_optimization_zip'}
