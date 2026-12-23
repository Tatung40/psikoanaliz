"""Deterministic arithmetic and mocked diagnostics only; no IRT fit or RNG draws."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core import joint_dif_boundary as b
from core.joint_dif_inference import planned_holm


@pytest.mark.parametrize('model,d,critical', [
    ('3PL',1,21.742199241171217),('3PL',2,23.069426175134144),('3PL',4,25.6884625094231),
    ('4PL',1,37.06647530942134),('4PL',2,38.300807010835484),('4PL',4,40.75588337449806),
])
def test_critical_values_monotonicity_and_range(model,d,critical):
    assert abs(b.p_boundary_upper_bound(critical,d,model)-.05) <= 1e-12
    values=[b.p_boundary_upper_bound(x,d,model) for x in [0,1,10,40,100,1000]]
    assert values[0]==1 and all(0<=p<=1 for p in values)
    assert all(a>=c for a,c in zip(values,values[1:]))


@pytest.mark.parametrize('lr', [np.nan,np.inf,-np.inf,-1.,-1e-14,True,'2'])
def test_no_clipping_or_reference_fallback(lr):
    with pytest.raises(ValueError): b.p_boundary_upper_bound(lr,2,'3PL')


@pytest.mark.parametrize('d', [0,-1,1.5,True,np.nan])
def test_stored_integer_parameter_difference_required(d):
    with pytest.raises(ValueError): b.p_boundary_upper_bound(10,d,'3PL')


def test_fixed_model_dimensions_and_frozen_protocol():
    assert dict(b.NUISANCE_DIMENSIONS)=={'3PL':12,'4PL':24}
    with pytest.raises(TypeError): b.NUISANCE_DIMENSIONS['3PL']=1
    with pytest.raises(ValueError): b.p_boundary_upper_bound(10,2,'2PL')
    assert hashlib.sha256((b.ROOT/b.PROTOCOL).read_bytes()).hexdigest()==b.PROTOCOL_SHA256
    import inspect
    source=inspect.getsource(b.p_boundary_upper_bound)
    assert 'd+m-1' in source and 'd+m)' in source
    assert 'cdf(' not in source and 'active' not in source and 'studied' not in source


def fit(model='4PL',ll=-100.,parameters=60):
    def engine():
        q=[dict(discrimination=np.array([1.]),difficulty=np.array([0.]),guessing=np.array([.1]),upper=np.array([.9])) for _ in range(12)]
        return SimpleNamespace(n_items=12, q=q, get_item_parameters=lambda j:q[j])
    engines=[engine() for _ in range(3)]
    return SimpleNamespace(converged=True,log_likelihood=ll,n_parameters=parameters,
                           group_labels=['reference','F0','F1'],
                           latent_distributions=[SimpleNamespace(mean=np.array([0.]),cov=np.array([[1.]])) for _ in range(3)],
                           model=SimpleNamespace(get_group_model=lambda i:engines[i]))


def context():
    return dict(Model='4PL',Items=[f'M{i}' for i in range(1,13)],Anchors=['M1','M2','M4','M5','M6','M8','M9','M10','M11','M12'],
                Studied=['M3','M7'],Data_SHA256='deterministic-unit-test-only',max_iter=20000,tol=1e-9,n_quadpts=61,
                scope=['reference','F0','F1'],free_discrimination=['M3','M7'],free_intercepts=['M3','M7'])


def attach(f,c):
    # A deliberately mocked diagnostic receipt, not executed scientific evidence.
    r=dict(fit_binding=b.fit_binding(f,c),source_sha256=b.source_fingerprints(),runtime=b.runtime_identity(),
           r_runtime={'R':'4.6.1','mirt':'1.48'},accepted_optimum=True,independent_r=True,
           stability_r=1e-6,latent_abs=1e-6,native_mapping_error=0.,r_mapping_error=0.,
           common_loglik_python=f.log_likelihood,common_loglik_r=f.log_likelihood,native_loglik=f.log_likelihood,
           lambda_min_residual=.1,condition_residual=100.)
    for name in ('kkt_native_python','kkt_native_r','kkt_common_python','kkt_common_r'):r[name]=1e-7
    for suffix in ('r','common_r','common_python'):r['lambda_min_'+suffix]=.1;r['condition_'+suffix]=100.
    f.joint_dif_diagnostics=r
    return r


@pytest.mark.parametrize('family,value', [('discrimination',.1),('discrimination',5),('difficulty',-6),('difficulty',6),('guessing',.5),('upper',.5)])
def test_computational_walls_rejected(family,value):
    f=fit();f.model.get_group_model(0).q[0][family][0]=value
    assert 'COMPUTATIONAL_WALL' in b.computational_bound_reasons(f,'4PL')


def test_genuine_faces_do_not_select_m_and_ridge_flatness_refuse():
    f=fit()
    for i in range(3):
        for q in f.model.get_group_model(i).q:q['guessing'][0]=0.;q['upper'][0]=1.
    assert b.computational_bound_reasons(f,'4PL')==[]
    f.latent_distributions[1].cov[0,0]=1e-6
    assert 'F0/covariance_floor' in b.computational_bound_reasons(f,'4PL')
    f=fit()
    for i in range(3):f.model.get_group_model(i).q[0]['guessing'][0]=.5;f.model.get_group_model(i).q[0]['upper'][0]=.5
    assert 'FLAT_OR_UNORDERED_ASYMPTOTES' in b.computational_bound_reasons(f,'4PL')


@pytest.mark.parametrize('field,value', [('lambda_min_common_python',0),('lambda_min_r',-1),('condition_common_r',1e8+1),
                                       ('stability_r',.002),('kkt_common_python',1.1e-5),('accepted_optimum',False),
                                       ('lambda_min_residual',0),('condition_residual',1e8+1)])
def test_current_fit_information_and_kkt_gates(field,value):
    f=fit();c=context();r=attach(f,c);assert b.fit_evidence(f,c,'4PL')[0] is not None
    r[field]=value;assert b.fit_evidence(f,c,'4PL')[0] is None


def test_missing_changed_or_wrong_environment_receipt_never_implies_pass():
    f=fit();c=context();assert b.fit_evidence(f,c,'4PL')[0] is None
    r=attach(f,c);r['runtime']['mirt']='wrong';assert b.fit_evidence(f,c,'4PL')[0] is None
    r=attach(f,c);r['source_sha256'][b.PROTOCOL]='0'*64;assert b.fit_evidence(f,c,'4PL')[0] is None
    attach(f,c);c['Data_SHA256']='another-data-set';assert b.fit_evidence(f,c,'4PL')[0] is None


def result_and_cache(lr=60.):
    c=context();meta={k:v for k,v in c.items() if not k.startswith('free_') and k!='scope'};meta['Groups']=c['scope']
    design=dict(scope=tuple(c['scope']),family='Omnibus',item='M3',H1=(['M3','M7'],['M3','M7']),H0=(['M7'],['M7']))
    h1=fit(ll=-100.,parameters=60);h0=fit(ll=-100.-lr/2 if np.isfinite(lr) else -130.,parameters=56)
    cache={}
    for f,free in [(h0,design['H0']),(h1,design['H1'])]:
        ctx=dict(c,free_discrimination=free[0],free_intercepts=free[1]);attach(f,ctx)
        cache[(design['scope'],tuple(free[0]),tuple(free[1]))]=f
    if not np.isfinite(lr):h0.log_likelihood=np.nan
    table=pd.DataFrame([dict(Contrast='Omnibus',Family='Omnibus',Item='M3',LR=lr,df=4),
                        dict(Contrast='Omnibus',Family='Omnibus',Item='M7',LR=lr,df=4)])
    return dict(metadata=meta,tables={'DIF':table}),cache,[design,dict(design,item='M7')]


def test_pipeline_uses_stored_lr_df_and_no_alternative_after_gate_failure():
    r,cache,designs=result_and_cache();out=b.apply_boundary_inference(r,cache,designs)['tables']['DIF']
    assert out.p.notna().all() and np.allclose(out.Holm,out.p*2)
    for lr in [np.nan,-1.]:
        r,cache,designs=result_and_cache(lr);out=b.apply_boundary_inference(r,cache,designs)['tables']['DIF']
        assert out.p.isna().all() and out.Holm.isna().all()


def test_v2_receipt_pairs_drive_fixed_family_holm_without_legacy_fields(monkeypatch):
    from types import SimpleNamespace
    from core import joint_dif_receipt as receipt
    r,cache,designs=result_and_cache()
    entries=[];engine={'current':'test-engine'}
    monkeypatch.setattr(receipt,'engine_identity',lambda:engine)
    for design,row in zip(designs,r['tables']['DIF'].to_dict('records')):
        contrast=dict(model='4PL',family=design['family'],item=design['item'],
                      groups=list(design['scope']),d=4,m=24,scope=list(design['scope']))
        call_id='call-'+design['item']
        current_fits=[];current_bindings=[]
        for hypothesis,free in zip(('H0','H1'),(design['H0'],design['H1'])):
            fit=cache[(design['scope'],tuple(free[0]),tuple(free[1]))]
            if not hasattr(fit,'n_iterations'):fit.n_iterations=0
            current_fits.append(fit)
            context=dict(model='4PL',scope=list(design['scope']),family=design['family'],
                item=design['item'],hypothesis=hypothesis,
                free_discrimination=list(free[0]),free_intercepts=list(free[1]))
            current_bindings.append(b.fit_binding(fit,context))
        pair=tuple(SimpleNamespace(receipt_id=call_id+'-'+h,
                    document=dict(hypothesis=h,pair_binding='pair-'+design['item'],
                        call_id=call_id,engine=engine,fit=dict(loglik=float(fit.log_likelihood),
                            n_parameters=int(fit.n_parameters),converged=bool(fit.converged),
                            iterations=int(fit.n_iterations)),
                        contrast=contrast,diagnostics=dict(LR_signed=float(row['LR']),
                            common_loglik_python=float(fit.log_likelihood))))
                   for h,fit in zip(('H0','H1'),current_fits))
        entries.append(dict(receipts=pair,error='',call_id=call_id,
            receipt_ids=tuple(value.receipt_id for value in pair),
            current_engine=engine,current_fit_bindings=tuple(current_bindings)))
    monkeypatch.setattr(receipt,'diagnostic_reasons',lambda value:[])
    out=b.apply_boundary_inference(r,cache,designs,receipt_pairs=entries)['tables']['DIF']
    expected=np.array([b.p_boundary_upper_bound(60.,4,'4PL')]*2)
    assert np.allclose(out.p,expected) and np.allclose(out.Holm,expected*2)
    bad=deepcopy(entries)
    bad[0]['receipts'][1].document['diagnostics']['common_loglik_python'] += .001
    out=b.apply_boundary_inference(r,cache,designs,receipt_pairs=bad)['tables']['DIF']
    assert np.isnan(out.p.iloc[0]) and np.isfinite(out.p.iloc[1])
    entries[1]=dict(receipts=None,error='ENGINEERING_LIMIT')
    out=b.apply_boundary_inference(r,cache,designs,receipt_pairs=entries)['tables']['DIF']
    assert np.isfinite(out.p.iloc[0]) and np.isnan(out.p.iloc[1])
    assert out.Holm.iloc[0]==min(1,2*out.p.iloc[0]) and np.isnan(out.Holm.iloc[1])


def test_missing_member_keeps_a_planned_one_slot():
    assert np.allclose(planned_holm([.03,1.],2),[.06,1.])
    assert np.allclose(planned_holm([.01,.04,1.,1.,1.,1.],6)[:2],[.06,.2])
    assert np.isnan(planned_holm([.03,np.nan],2)[1])
    assert planned_holm([.03,np.nan],2)[0]==.06