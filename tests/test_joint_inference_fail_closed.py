"""Deterministic Phase-A tests: no simulation, estimator, or stochastic draw."""
from types import SimpleNamespace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import python_mirt_dif as dif
from core.joint_dif_inference import planned_holm, native_latent_bounds


def test_planned_holm_retains_failed_and_unavailable_slots():
    p = [.01, .04, .03, np.nan, .005]
    assert np.allclose(planned_holm(p, 5)[[0, 1, 2, 4]], [.04, .09, .09, .025])
    assert np.isnan(planned_holm(p, 5)[3])
    assert np.allclose(planned_holm(p, 6)[[0, 1, 2, 4]], [.05, .12, .12, .03])
    assert np.isnan(planned_holm([np.nan, np.nan], 6)).all()
    for n in [1, True, 2.5]:
        with pytest.raises(ValueError): planned_holm([.01, np.nan], n)
    with pytest.raises(ValueError): planned_holm([np.inf], 2)


@pytest.mark.parametrize('model,family', [('1PL','Uniform'),('2PL','Omnibus'),('GRM','Uniform'),('PCM','Uniform'),('GPCM','Nonuniform'),('RSM','Location')])
@pytest.mark.parametrize('override', [False, True])
def test_joint_public_p_holm_and_decisions_fail_closed(model, family, override, monkeypatch):
    import mirt
    from core import python_mirt_dif_rsm as rsm
    data = pd.DataFrame({'A':[0,1,0], 'B':[1,0,1], 'C':[0,1,0], 'g':['R','F0','F1']})
    names = ['reference','F0','F1']
    monkeypatch.setattr(dif, '_joint_prepare', lambda *a: (data[['A','B','C']], np.array(names), names, [0,1], pd.DataFrame(), 0))
    monkeypatch.setattr(dif, 'check_fit', lambda *a: None)
    monkeypatch.setattr(dif, '_check_equal', lambda *a: None)
    monkeypatch.setattr(dif, '_active_bounds', lambda *a: [])
    monkeypatch.setattr(dif, 'gate', lambda *a: (2., 2, 'mocked regular fit'))
    monkeypatch.setattr(mirt, 'fit_multigroup', lambda *a, **kw: SimpleNamespace(converged=True,n_parameters=10,log_likelihood=-100.,n_iterations=0,latent_distributions=[],group_labels=[]))
    def rsm_fit(y, groups, scope, free, *a, **kw):
        return SimpleNamespace(log_likelihood=-100.+len(free), n_parameters=10+(len(scope)-1)*len(free), converged=True,active=0,kkt_per_person=0.,n_iterations=0)
    monkeypatch.setattr(rsm, 'fit', rsm_fit)
    r = dif.analyze_joint(data, items=['A','B','C'], group='g', levels=['R','F0','F1'], model=model,
                          anchors=['A','B'], studied=['C'], families=[family], withhold_unverified=not override)
    t = r['tables']['DIF']
    assert t.p_uncertified.isna().all() and t.Holm_uncertified.isna().all()
    assert t.Decision.eq('WITHHELD').all() and not r['metadata']['Inference']
    assert t.loc[t.Contrast.eq('Omnibus'), 'Planned_family_size'].eq(1).all()
    assert t.loc[t.Contrast.eq('Pairwise'), 'Planned_family_size'].eq(3).all()


def test_actual_latent_update_floor_and_nonfinite_coordinates_are_detected():
    dist = lambda mean,var: SimpleNamespace(mean=np.array([mean]),cov=np.array([[var]]))
    fit = SimpleNamespace(group_labels=['reference','F0','F1'],latent_distributions=[dist(0,1),dist(0,1e-6),dist(np.inf,1)])
    assert native_latent_bounds(fit) == ['F0/covariance_floor','F1/invalid_latent']
    fit.latent_distributions = [dist(0,1),dist(-.5,1.5),dist(.5,.75)]
    assert native_latent_bounds(fit) == []


@pytest.mark.parametrize('model', ['1PL','2PL','GRM','PCM','GPCM'])
def test_complete_data_only_refusal_before_any_fit(model):
    x = np.tile([[0,1,0],[1,0,1]], (18,1)).astype(float)
    frame = pd.DataFrame(x,columns=['A','B','C']); frame['g'] = np.repeat(['R','F0','F1'],12)
    frame.loc[0,'A'] = np.nan
    with pytest.raises(ValueError): dif._joint_prepare(frame,['A','B','C'],'g',['R','F0','F1'],model,None)


def test_pilot_protocol_is_prospective_and_not_certification():
    p = json.loads(Path('validation/python_mirt_dif_joint/INFERENCE_PILOT_PROTOCOL.json').read_text())
    assert p['scope']['groups'] == 3 and p['replications'] == 100
    assert p['budget']['aggregate_cpu_hours'] == 60
    assert p['scope']['excluded'] == ['3PL','4PL','NRM']
    assert p['R_subsample']['limits']['loglik_abs'] == .001
    assert 'ROBUSTNESS STRESS' in p['cells']['N6']['class']
