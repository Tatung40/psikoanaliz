"""Independent derivatives, physical KKT, export provenance and exact source reversal."""
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.python_mirt_dif import analyze_joint, holm
from validation.python_mirt_dif_joint.common import evaluate, from_python, logprob
from validation.python_mirt_dif_joint.recovery import Likelihood, derivative_check, diagnostics


def small(model, scheme='python'):
    names=[f'M{i}' for i in range(1,13)] if model!='NRM' else [f'M{i:02}' for i in range(1,9)]
    y=np.indices((2,)*len(names)).reshape(len(names),-1).T[:24]
    frame=pd.DataFrame(np.tile(y,(2,1)),columns=names); frame['G3']=['R']*len(y)+['F0']*len(y)
    q=dict(slopes=[0.,-.5],intercepts=[0.,.3]) if model=='NRM' else dict(discrimination=[1.2],difficulty=[.3],guessing=[.1],upper=[.9])
    if model=='3PL':q['upper']=[1.]
    c={'reference':dict(mean=0.,var=1.,items=[q.copy() for _ in names]),'F0':dict(mean=.7,var=.04,items=[q.copy() for _ in names])}
    row=SimpleNamespace(Model=model,Fixture='ordinal' if model=='NRM' else 'binary',Groups='reference | F0',Free_slopes='',Free_intercepts='')
    return Likelihood(row,c,frame,scheme=scheme),c,frame


@pytest.mark.parametrize('model',['NRM','3PL','4PL'])
@pytest.mark.parametrize('scheme',['python','r','exact'])
def test_physical_analytic_derivatives_against_independent_likelihood(model,scheme):
    f,c,frame=small(model,scheme)
    data={g:frame.loc[frame.G3==('R' if g=='reference' else g),f.names].to_numpy(int) for g in f.scope}
    ll,_=evaluate(model,c,data,f.scope,scheme,from_python)
    assert abs(f(f.x)[0]-ll)<1e-10
    assert max(derivative_check(f,f.x))<1e-5
    if scheme=='python':
        from validation.python_mirt_dif_joint.common import nodes
        theta,lw,_=nodes('python',.7,.04)
        # Ensure this fixture can detect omission of the GH mass normalizer.
        assert abs(np.exp(lw)@((theta-.7)/.04))>.001


def test_physical_boundary_kkt_signs():
    f,_,_=small('4PL'); x=f.x.copy()
    for i,k in enumerate(f.keys):
        if k[0]=='c':x[i]=0.
        if k[0]=='u':x[i]=1.
    d=diagnostics(f,x)
    assert len(d['active'])==24 and np.isfinite(d['kkt_per_person'])
    assert any(abs(v['physical_score'])>1e-4 for v in d['active'])


def test_infeasible_root_is_not_an_active_boundary_solution():
    f,_,_=small('NRM'); x=f.x.copy(); i=next(i for i,k in enumerate(f.keys) if k[0]=='t'); x[i]=-6.7
    d=diagnostics(f,x)
    assert not d['feasible'] and len(d['violations'])==1 and not d['active']


def test_native_rsm_partial_invariance_requires_global_step_support():
    from mirt.models.polytomous import RatingScaleModel
    from mirt.multigroup.model import MultigroupModel
    from mirt.multigroup.invariance import InvarianceSpec
    m=MultigroupModel(RatingScaleModel(4,3),2)
    with pytest.raises(ValueError,match='thresholds does not contain item-specific values'):
        InvarianceSpec('strict',free_intercepts=[3]).apply_to_model(m)


@pytest.mark.parametrize('r_build', [
    'R version 4.6.1 (2026-06-24)',
    'R version 4.6.1 (2026-06-24 ucrt)',
])
def test_recovery_summary_accepts_exact_r_release_on_supported_builds(tmp_path, r_build):
    from validation.python_mirt_dif_joint.summarize_recovery import _assert_reference_runtime
    versions = tmp_path/'r_cross_versions.txt'
    versions.write_text(f'{r_build}\nmirt 1.48\nnloptr 2.2.1\n')
    _assert_reference_runtime(versions)


@pytest.mark.parametrize('runtime', [
    'R version 4.6.2 (2026-10-29)\nmirt 1.48\n',
    'R version 4.6.1 (2026-06-24 ucrt)\nmirt 1.49\n',
])
def test_recovery_summary_rejects_unregistered_runtime(tmp_path, runtime):
    from validation.python_mirt_dif_joint.summarize_recovery import _assert_reference_runtime
    versions = tmp_path/'r_cross_versions.txt'
    versions.write_text(runtime)
    with pytest.raises(AssertionError):
        _assert_reference_runtime(versions)


def test_unavailable_tests_match_r_default_holm_family():
    assert np.allclose(holm([.01,np.nan,.04])[[0,2]],[.02,.04])
    assert np.isnan(holm([np.nan])).all()
    with pytest.raises(ValueError,match='Families'):
        analyze_joint(pd.DataFrame(),items=[],group='g',levels=[],model='2PL',anchors=[],studied=[],families=['Uniform','Uniform'])


def test_independent_probabilities_preserve_tails_and_reject_invalid_parameters():
    from scipy.special import logsumexp
    th=np.array([-100.,0.,100.])
    for item in [('bin',8.,0.,0.,1.),('cum',8.,[1.,0.,-1.])]:
        lp=logprob(item,th,4)
        assert np.isfinite(lp).all() and np.allclose(logsumexp(lp,axis=1),0.,atol=1e-14)
    with pytest.raises(ValueError,match='asymptotes'):logprob(('bin',1.,0.,.8,.2),th,2)
    with pytest.raises(ValueError,match='thresholds'):logprob(('cum',1.,[0.,1.]),th,3)


def test_joint_export_uses_natural_refusal_without_internal_provenance():
    from reports.python_mirt_dif_joint_report import downloads
    meta=dict(Status='NOT CERTIFIED',Inference=False,R_evidence_scope='Fixtures only',Data_SHA256='abc',Limitations='WITHHELD')
    result=dict(metadata=meta,tables={'DIF':pd.DataFrame([dict(Item='=1+1',p_uncertified=np.nan,Holm_uncertified=np.nan,Decision='WITHHELD')])})
    b=downloads(result)
    for table in (pd.read_csv(io.BytesIO(b['csv'])),pd.read_excel(io.BytesIO(b['xlsx']))):
        assert table.p.isna().all() and table.Holm.isna().all() and 'Decision' not in table
        assert 'Data_SHA256' not in table and 'Explanation' not in table
    with zipfile.ZipFile(io.BytesIO(b['zip'])) as z:
        settings=json.loads(z.read('settings.json'))
        assert not {'Data_SHA256','Status','Engine','Inference','R_evidence_scope'} & set(settings)
        for name in ('settings.json','report.md','DIF.csv'):
            assert all(label.encode() not in z.read(name) for label in ('CERTIFIED','VALIDATED','WITHHELD'))
    with zipfile.ZipFile(io.BytesIO(b['xlsx'])) as z:
        assert b'<f>' not in z.read('xl/worksheets/sheet1.xml')


@pytest.mark.parametrize('locale',['tr','en'])
def test_joint_ui_rejects_unselected_reference_before_fitting(locale,monkeypatch):
    from streamlit.testing.v1 import AppTest
    import ui.python_mirt_dif_view as view
    from ui.i18n import LANGUAGE_KEY
    def forbidden(*args,**kwargs):raise AssertionError('Invalid reference must not invoke the estimator')
    monkeypatch.setattr(view,'analyze_joint',forbidden)
    data=pd.read_csv('tests/fixtures/irt_b10/data_dif2pl_mixed.csv')
    data['Grup']=np.where(data.Grup=='R','R',np.where(np.arange(len(data))%2==0,'F0','F1'))
    items=[f'M{i}' for i in range(1,5)];data=data[['Grup']+items]
    at=AppTest.from_file(str(Path('app.py').resolve()),default_timeout=60)
    for key,value in dict(raw_df=data,scored_df=None,item_cols=items,id_col=None,group_col='Grup',nav_page='MTK: Python mirt DIF').items():at.session_state[key]=value
    at.session_state[LANGUAGE_KEY]=locale
    at.run();at.checkbox(key='pmd_joint').check().run()
    at.multiselect(key='pmdj_groups').set_value(['F0','F1']).run()
    at.button(key='pmdj_run').click().run()
    assert not at.exception
    assert any('Referans grup seçili gruplara dahil olmalı' in e.value or 'reference group must be included' in e.value for e in at.error)
    assert not [b for b in at.get('download_button') if str(b.key).startswith('pmdj_download')]


@pytest.mark.parametrize('name',['core/python_mirt_dif.py','ui/python_mirt_dif_view.py'])
def test_joint_source_reversal_preserves_exact_baseline_and_detects_tampering(name,tmp_path):
    from validation.source_reversal import original_bytes
    root=Path(__file__).resolve().parents[1]
    expected=subprocess.check_output(['git','show','af8e4d93de7ec34703ae2437af39e141af61e65c:'+name],cwd=root)
    assert original_bytes(root,name)==expected
    target=tmp_path/name; target.parent.mkdir(parents=True); target.write_bytes((root/name).read_bytes()+b'\n# unregistered\n')
    assert original_bytes(tmp_path,name)!=expected
