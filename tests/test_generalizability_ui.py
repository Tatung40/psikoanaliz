"""The G-theory page: every step, invalidation, exports and both languages. ANOVA needs no R; REML runs where the pinned lme4 is."""
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from docx import Document
from streamlit.testing.v1 import AppTest

from core import example_datasets as E
from core import gtheory as G
from tests._ui_text import has_scripts
from tests.test_gtheory_engine import available, data, reml  # noqa: F401  (fixture)
from tests.test_word_standard import assert_word_standard

ROOT = Path(__file__).resolve().parents[1]
PAGE = 'Genellenebilirlik Kuramı (G ve D Çalışmaları)'
FILES = {'gt_xlsx', 'gt_zip', 'gt_r', 'gt_csv', 'gt_png', 'academic_word'}


def app(frame=None, design='p x i', estimators=(G.ANOVA,), **state):
    if frame is None:
        frame = data('p x i', 3, {'p': 12}).drop(columns='k')
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120)
    for key, value in dict(raw_df=frame, nav_page=PAGE, gt_design=design, gt_estimators=list(estimators), **state).items():
        at.session_state[key] = value
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.button(key='gt_run').click().run()
    assert not at.exception and not at.error, ([e.value for e in at.exception], [e.value for e in at.error])
    return at


def keys(at):
    return {b.key for b in at.get('download_button')}


@pytest.mark.parametrize('change', ['values', 'design', 'column', 'score', 'estimator', 'level'])
def test_changed_input_removes_results_and_downloads(change):
    at = app()
    assert 'gt_result' in at.session_state and FILES <= keys(at)
    if change == 'values':
        d = at.session_state['raw_df'].copy(); d.loc[0, 'score'] += .5
        at.session_state['raw_df'] = d
    if change == 'design':
        at.selectbox(key='gt_design').set_value('p x r')
    if change == 'column':
        at.selectbox(key='gt_col_i').set_value('p')
    if change == 'score':
        at.selectbox(key='gt_score').set_value('i')
    if change == 'estimator':
        at.multiselect(key='gt_estimators').set_value([G.ANOVA, G.REML])
    if change == 'level':
        at.selectbox(key='gt_level').set_value(.99)
    at.run()
    assert not at.exception and 'gt_result' not in at.session_state
    assert not keys(at) & (FILES | {'repro_py', 'repro_zip'})


def test_results_survive_reruns_navigation_and_language():
    at = app()
    assert has_scripts(at) and {'repro_py', 'repro_zip'} <= keys(at)
    before = at.session_state['gt_result']
    for language in ('en', 'tr'):
        at.radio(key='_presentation_locale_control').set_value(language).run()
        assert not at.exception and not at.error and at.session_state['gt_result'] is before


def test_selections_follow_the_language():
    at = app()
    before = at.session_state['gt_result']
    for language, estimator, design in (('en', 'ANOVA (expected mean squares)', 'p × i — persons crossed with items'),
                                        ('tr', 'ANOVA (beklenen kareler ortalaması)', 'p × i — bireyler maddelerle çaprazlanmış')):
        at.radio(key='_presentation_locale_control').set_value(language).run()
        chosen, selected = at.multiselect(key='gt_estimators').proto, at.selectbox(key='gt_design').proto
        assert chosen.set_value and list(chosen.raw_values) == [estimator]
        assert selected.set_value and selected.raw_value == design
        assert not at.exception and at.session_state['gt_result'] is before


def test_a_label_of_the_other_language_does_not_stop_the_page():
    """Streamlit can return the labels it displayed before a language change."""
    at = app()
    at.session_state['gt_estimators'] = ['ANOVA (expected mean squares)']
    assert not at.run().exception and not at.error


def test_target_and_scenarios_update_the_decision_study_without_a_new_g_study():
    at = app()
    before = at.session_state['gt_result']
    at.number_input(key='gt_target').set_value(.9).run()
    at.text_input(key='gt_d_p x i_i').set_value('2, 7, 9').run()
    assert not at.exception and at.session_state['gt_result'] is before
    shown = next(t.value for t in at.dataframe if "n′(i)" in t.value and len(t.value) == 3)
    expected = G.d_study(before, G.ANOVA, {'i': [2, 7, 9]})
    np.testing.assert_allclose(shown['Eρ²'].astype(float), expected.g, atol=5e-5)
    np.testing.assert_allclose(shown['Φ'].astype(float), expected.phi, atol=5e-5)
    at.text_input(key='gt_d_p x i_i').set_value('seven').run()
    assert not at.exception and at.session_state['gt_result'] is before
    assert any('tam sayı' in w.value for w in [*at.warning, *at.error])


def test_wide_table_gives_the_result_of_the_long_table():
    long = data('p x i', 3, {'p': 12})
    wide = long.pivot(index='p', columns='i', values='score').reset_index().set_axis(['person', 'A', 'B', 'C', 'D'], axis=1)
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120)
    for key, value in dict(raw_df=wide, item_cols=['A', 'B', 'C', 'D'], nav_page=PAGE, gt_estimators=[G.ANOVA]).items():
        at.session_state[key] = value
    at.run()
    at.radio(key='gt_format').set_value(next(o for o in at.radio(key='gt_format').options if o.startswith('Geniş'))).run()
    at.button(key='gt_run').click().run()
    assert not at.exception and not at.error
    expected = G.analyze(long, 'p x i', {'p': 'p', 'i': 'i'}, 'score', estimators=(G.ANOVA,))
    np.testing.assert_allclose(at.session_state['gt_result']['estimates'][G.ANOVA]['table'].raw, expected['estimates'][G.ANOVA]['table'].raw, rtol=1e-12)


@pytest.mark.parametrize('dataset', [d for d in E.registry().values() if d.family == 'gt'], ids=lambda d: d.id)
def test_every_example_runs_and_shows_complete_tables(dataset, monkeypatch):
    """Example of each design from the picker: a computed ANOVA table, no empty table, no repeated title."""
    if not available():
        monkeypatch.setattr(G.shutil, 'which', lambda name: None)
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120)
    at.session_state['nav_page'] = PAGE
    at.run()
    at.selectbox(key='examples_pick_' + PAGE).set_value(dataset.id).run()
    assert not at.exception and not at.error, ([e.value for e in at.exception], [e.value for e in at.error])
    if 'gt_mv_result' in at.session_state:
        assert {'gt_mv_xlsx', 'gt_mv_zip', 'academic_word'} <= keys(at)
    else:
        result = at.session_state['gt_result']
        assert FILES <= keys(at)
        table = result['estimates'][G.ANOVA]['anova']
        assert len(table) == len(result['plan']['components']) + len(result['plan']['fixed_terms']) + 1 and table.ss.notna().all() and table.ms.iloc[:-1].notna().all()
    frames = [t.value for t in at.dataframe if t.key is None or not str(t.key).startswith('examples')]
    assert frames and all(len(f) and len(f.columns) for f in frames)
    from tests.test_result_panels import assert_result_panels
    assert_result_panels(at)
    titles = [e.label for e in at.expander if e.dataframe or e.get('imgs')]
    assert 'ANOVA' in ' '.join(titles)
    assert len(titles) == len(set(titles)), sorted(t for t in titles if titles.count(t) > 1)
    assert not [t for t in titles if re.search(r'\(\d\)$', t)]


@pytest.mark.parametrize('language', ['tr', 'en'])
def test_exports_carry_the_displayed_values(language):
    from tools.audit_i18n import NAMES, has_turkish
    at = app(data('p x (r:i)', 2, {'p': 12}).drop(columns='k'), 'p x (r:i)', _presentation_locale=language)
    at.radio(key='_presentation_locale_control').set_value(language).run()
    result = at.session_state['gt_result']
    table = result['estimates'][G.ANOVA]['table']
    raw = at.session_state['_academic_history'][PAGE]
    raw = raw['legacy_docx'][0] if 'legacy_docx' in raw else raw['docx']
    document = Document(raw if hasattr(raw, 'read') else io.BytesIO(raw))
    if language == 'tr':
        assert_word_standard(document)
    cells = [[c.text for c in row.cells] for t in document.tables for row in t.rows]
    for label, value in zip(table.source, table.raw):
        assert any(row[0] == label and f'{value:.4f}' in row for row in cells), (label, value)
    if language == 'en':
        from reports import gtheory_outputs as O
        from ui.i18n import export_bytes
        payload = export_bytes(raw.getvalue() if hasattr(raw, 'getvalue') else raw, 'a.docx', locale='en')
        script = O.r_script(result, at.session_state['raw_df'], {f: f for f in 'pir'}, 'score', {'i': [2, 4], 'r': [1, 2]}, 'en')
        lines = [p.text for p in Document(io.BytesIO(payload)).paragraphs] + script.splitlines()
        assert not [line for line in lines if has_turkish(NAMES.sub('', line))]


@pytest.mark.parametrize('design,fixed', [('p x (r:i)', ()), ('p x i x r', ('i',))])
def test_downloaded_r_code_reproduces_the_results(reml, design, fixed, tmp_path):  # noqa: F811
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


def test_no_table_brings_an_unnamed_row_number_into_the_workbook(monkeypatch):
    import ui.gtheory_view as V
    original, books = V._xlsx, []
    monkeypatch.setattr(V, '_xlsx', lambda tables: books.append(dict(tables)) or original(tables))
    at = app(data('p x i x r', 5, {'p': 12}).drop(columns='k'), 'p x i x r')
    at.number_input(key='gt_target').set_value(.9).run()      # the smallest design is not the first candidate
    assert not at.exception and len(books[-1]['En küçük desenler'])
    for name, sheet in pd.read_excel(io.BytesIO(original(books[-1])), sheet_name=None).items():
        assert not [c for c in sheet.columns if str(c).startswith('Unnamed')], name


def test_workbook_and_bundle_hold_unrounded_results():
    from reports import gtheory_outputs as O
    from ui.dimensionality_localfit_view import _xlsx, _zip
    d = data('p x i x r', 5, {'p': 12})
    result = G.analyze(d, 'p x i x r', {f: f for f in 'pir'}, 'score', estimators=(G.ANOVA,))
    tables = O.full_tables(result, {f: f for f in 'pir'}, {})
    book = pd.read_excel(io.BytesIO(_xlsx(tables)), sheet_name=None)
    assert all(len(f) for f in book.values())
    components = next(f for name, f in book.items() if name.startswith('ANOVA ') and 'Varyans kestirimi' in f)
    np.testing.assert_allclose(components['Varyans kestirimi'], result['estimates'][G.ANOVA]['table'].raw, rtol=1e-12)
    np.testing.assert_allclose(book['ANOVA']['Kareler toplamı'].dropna(), result['estimates'][G.ANOVA]['anova'].ss, rtol=1e-12)
    archive = zipfile.ZipFile(io.BytesIO(_zip({'a.json': json.dumps(result['settings'], default=str).encode()})))
    assert archive.testzip() is None


def test_reml_on_the_page(reml):  # noqa: F811
    at = app(estimators=(G.ANOVA, G.REML))
    result = at.session_state['gt_result']
    a, r = (result['estimates'][k]['table'].raw for k in (G.ANOVA, G.REML))
    assert (a > 0).all() and not result['refused']
    np.testing.assert_allclose(r, a, atol=1e-4 * a.sum())
    assert result['estimates'][G.REML]['diagnostics']['versions']['lme4_DESCRIPTION'] == '2.1-0'
