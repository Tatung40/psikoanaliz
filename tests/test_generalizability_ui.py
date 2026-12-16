from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from tests._ui_text import has_scripts, scripts

ROOT=Path(__file__).resolve().parents[1]
PAGE='Genellenebilirlik Kuramı (G ve D Çalışmaları)'



pytestmark = pytest.mark.usefixtures('fake_r')

@pytest.fixture
def fake_r(monkeypatch):
    """UI wiring only. Actual REML numerics use the eight independent R cases."""
    import json,types,numpy as np
    from core import generalizability_advanced as ga
    real_run=ga.subprocess.run
    calls=[]
    monkeypatch.setattr(ga.shutil,'which',lambda name:'/fixture/Rscript'if name=='Rscript'else None)
    def run(command,*a,**kw):
        if len(command)<2 or not str(command[1]).endswith('gtheory_reml.R'):
            return real_run(command,*a,**kw)
        calls.append(command)
        design=command[3];folder=Path(command[4]);d=pd.read_csv(command[2])
        terms,residual=ga._terms(design)
        pd.DataFrame({'source':terms+[residual],'Variance':[1.]+[.2]*len(terms)}).to_csv(folder/'variance.csv',index=False)
        n=d.p.nunique()
        pd.DataFrame({'term':['p']*n,'level':range(n),'deviation':np.linspace(-1,1,n),'conditional_sd':[.1]*n}).to_csv(folder/'random_effects.csv',index=False)
        pd.DataFrame(columns=['source','lower','upper']).to_csv(folder/'profile_ci.csv',index=False)
        diag=dict(converged=True,singular=False,hessian_pd=True,hessian_min=1.,max_scaled_gradient=0.,
            intercept=0.,logLik=-10.,AIC=26.,BIC=28.,versions={'R':'UI FIXTURE / NOT NUMERICAL EVIDENCE','lme4':'2.1-0'})
        (folder/'diagnostics.json').write_text(json.dumps(diag))
        return types.SimpleNamespace(returncode=0,stdout='UI fixture; no numerical claim',stderr='')
    monkeypatch.setattr(ga.subprocess,'run',run)
    return calls


def app():
    d=pd.read_csv(ROOT/'validation/generalizability/balanced.csv')
    d=d[d.r==0].drop(columns='r').reset_index(drop=True)
    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60)
    at.session_state['raw_df']=d
    at.session_state['nav_page']=PAGE
    at.run()
    assert not at.exception
    at.button(key='gt_run').click().run()
    assert not at.exception and not at.error
    return at


@pytest.mark.parametrize('change',['values','design','column','score','scenario','target','invalid'])
def test_stale_all_downloads_and_results_suppressed(change):
    at=app()
    assert len(at.get('download_button')) >= 4
    assert 'gt_result' in at.session_state
    if change=='values':
        d=at.session_state['raw_df'].copy(); d.loc[0,'score']+=.5
        at.session_state['raw_df']=d
    if change=='design':at.selectbox(key='gt_design').set_value('p x r')
    if change=='column':at.selectbox(key='gt_col_i').set_value('p')
    if change=='score':at.selectbox(key='gt_score').set_value('i')
    if change=='scenario':at.text_input(key='gt_d_p x i_i').set_value('3,4')
    if change=='target':at.number_input(key='gt_target').set_value(.9)
    if change=='invalid':at.text_input(key='gt_d_p x i_i').set_value('bad')
    at.run()
    assert not at.exception
    assert 'gt_result' not in at.session_state
    assert not at.get('download_button')


def test_unchanged_results_persist_navigation_and_python_export():
    at=app()
    assert any(b.key=='nav_Genellenebilirlik Kuramı (G ve D Çalışmaları)' for b in at.button)
    assert has_scripts(at)
    assert {b.key for b in at.get('download_button')} >= {'gt_xlsx','gt_zip','gt_csv','gt_png','repro_py','repro_zip'}
    result=at.session_state['gt_result']
    at.run()
    assert not at.exception and not at.error
    assert at.session_state['nav_page']==PAGE
    pd.testing.assert_frame_equal(at.session_state['gt_result']['g'],result['g'])
    assert {b.key for b in at.get('download_button')} >= {'gt_xlsx','gt_zip','gt_csv','gt_png','repro_py','repro_zip'}


def test_wide_input_canonical_reml_routing():
    at=app()
    d=at.session_state['raw_df'].pivot(index='p',columns='i',values='score').reset_index()
    d.columns=['person','A','B','C']
    at.session_state['raw_df']=d
    at.session_state['item_cols']=['A','B','C']
    at.radio(key='gt_format').set_value('Geniş (birey × madde)').run()
    at.button(key='gt_run').click().run()
    assert not at.exception and not at.error
    assert at.session_state['gt_result']['settings']['design']=='p x i'
