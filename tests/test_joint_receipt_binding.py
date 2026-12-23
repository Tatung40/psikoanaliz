"""Deterministic identity records only: no fitted or mocked eligibility."""
from copy import deepcopy
from dataclasses import FrozenInstanceError,replace

import numpy as np
import pytest

from core.joint_dif_receipt import *


def context():
    y=np.array([[0,1],[1,0]],dtype=np.int64);g=np.array(['R','F'],dtype=object)
    return dict(call_id='engineering-call-1',hypothesis='H0',contrast=dict(model='3PL',family='Uniform',scope=['R','F'],item='M3',groups=['R','F'],d=1,m=12),
        inputs=dict(data_sha256=digest(y),group_vector_sha256=digest(g),original_levels=['R','F'],category_labels=[0,1],reference_group='R',anchor_map={'M1':'all'},equality_map={'M3':['R','F']},bounds_spec={'a':[.1,5]},quadrature=dict(scheme='native',n_quadpts=61,nodes_hash='nodes',weights_hash='weights',theta_limits=None)),
        engine=dict(python='engineering',python_build='engineering',numpy='engineering',scipy='engineering',
                    mirt='engineering',pandas='engineering',platform='engineering',
                    source_sha256={'kernel':'source'},parity_manifest_id=None),
        fit=dict(coefficient_hash_physical=digest(np.array([1.,0.,0.])),latent_hash=digest(np.array([0.,1.])),loglik=-3.,n_parameters=3,converged=False,iterations=0,feasible=True,computational_walls=[],genuine_faces=['g=0'],optimizer_termination='no optimizer used in this identity fixture',start_policy='not a fitted point'),pair_binding='pair1')


def test_receipt_is_immutable_and_detached_from_caller():
    c=context();r=make_receipt(c,{})
    assert verify_binding(r,c)==(True,'')
    with pytest.raises(FrozenInstanceError):r.receipt_id='x'
    doc=r.document;doc['inputs']['original_levels'].reverse()
    assert verify_binding(r,c)==(True,'')
    c['inputs']['original_levels'].reverse();assert not verify_binding(r,c)[0]
    assert not verify_binding(replace(r,_payload=r._payload+b' '),context())[0]


@pytest.mark.parametrize('section,key,value',[
 ('inputs','data_sha256',digest(np.array([[1,1],[1,0]],dtype=np.int64))),
 ('inputs','group_vector_sha256',digest(np.array(['F','R'],dtype=object))),
 ('inputs','original_levels',['F','R']),('inputs','category_labels',[1,0]),
 ('inputs','reference_group','F'),('inputs','anchor_map',{'M1':'R'}),
 ('inputs','equality_map',{'M3':['R']}),('inputs','bounds_spec',{'a':[.1,6]}),
 ('fit','coefficient_hash_physical',digest(np.array([1.+1e-12,0.,0.]))),
 ('fit','latent_hash',digest(np.array([.1,1.]))),('fit','loglik',-3.+1e-12),
 ('fit','n_parameters',4),('engine','source_sha256',{'kernel':'stale'}),
 ('engine','python','another version'),('engine','parity_manifest_id','stale'),
])
def test_every_recorded_identity_change_refuses(section,key,value):
    c=context();r=make_receipt(c,{});c[section][key]=value;assert not verify_binding(r,c)[0]


@pytest.mark.parametrize('key,value',[('n_quadpts',201),('nodes_hash','changed'),('weights_hash','changed'),('scheme','common'),('theta_limits',[-6,6])])
def test_quadrature_changes_refuse(key,value):
    c=context();r=make_receipt(c,{});c['inputs']['quadrature'][key]=value;assert not verify_binding(r,c)[0]


def test_swapped_hypotheses_contrasts_pair_and_invocation_refuse():
    c=context();r=make_receipt(c,{})
    for key,value in [('hypothesis','H1'),('call_id','another call'),('pair_binding','pair2')]:
        d=deepcopy(c);d[key]=value;assert not verify_binding(r,d)[0]
    d=deepcopy(c);d['contrast']['item']='M7';assert not verify_binding(r,d)[0]
    assert new_call_id()!=new_call_id()


def test_invalid_records_and_nonfinite_values_never_become_receipts():
    for value in [np.nan,np.inf,-np.inf]:
        c=context();c['fit']['loglik']=value
        with pytest.raises(ValueError):make_receipt(c,{})
    c=context();c['contrast']['m']=1
    with pytest.raises(ValueError):make_receipt(c,{})
    c=context();c['fit']['accepted_optimum']=True
    with pytest.raises(ValueError):make_receipt(c,{})


def test_no_parity_no_inference_and_production_guard_defaults_off(monkeypatch):
    r=make_receipt(context(),{});v=public_inference(r)
    assert v['p'] is None and v['Holm'] is None
    assert v['Explanation']==UNAVAILABLE
    assert not any(x in v['Explanation'] for x in ('CERTIFIED','VALIDATED','WITHHELD'))
    monkeypatch.delenv('ESER_JOINT_DIF_V2_ACTIVE',raising=False)
    assert not production_activation_requested()
    monkeypatch.setenv('ESER_JOINT_DIF_V2_ACTIVE','1')
    assert production_activation_requested()


def test_production_adapter_is_zero_cost_when_disabled_and_wall_fails_closed(monkeypatch):
    from core import joint_dif_receipt as receipt
    monkeypatch.delenv('ESER_JOINT_DIF_V2_ACTIVE',raising=False)
    monkeypatch.setattr(receipt,'DiagnosticSession',lambda *a,**k: (_ for _ in ()).throw(AssertionError('must not run')))
    kw=dict(model='3PL',responses=np.zeros((1,12),int),original_groups=np.array(['R']),
            item_order=[f'M{i}' for i in range(12)],original_levels=['R'],canonical_levels=['reference'],
            category_labels=[0,1],anchors=[],settings=dict(max_iter=1,tol=1e-9,n_quadpts=61),total_wall_seconds=1.)
    assert receipt.production_receipts({},[],**kw) is None
    monkeypatch.setenv('ESER_JOINT_DIF_V2_ACTIVE','1')
    out=receipt.production_receipts({},[{}],**dict(kw,total_wall_seconds=66.))
    assert out==[dict(receipts=None,error='TOTAL_WALL_LIMIT')]


def test_typed_array_identity_preserves_byte_and_label_types():
    a=np.array([1.,0.]);b=a.copy();b.view(np.uint8)[0]^=1
    assert digest(a)!=digest(b)
    assert digest(np.array([1,'R'],dtype=object))!=digest(np.array(['1','R'],dtype=object))


def test_actual_array_binding_covers_order_and_effective_quadrature():
    kw=dict(item_order=['A','B'],original_levels=['R','F'],category_labels=[0,1],reference_group='R',anchor_map={'A':['R','F']},equality_map={'B':['R']},bounds_spec={'g':[0,.5]},quadrature=dict(scheme='native',n_quadpts=2,nodes=np.array([-1.,1.]),weights=np.array([.5,.5]),theta_limits=None))
    y=np.array([[0,1],[1,0]]);g=np.array(['R','F'])
    a=input_identity(y,g,**kw)
    for key,value in [('item_order',['B','A']),('original_levels',['F','R']),('category_labels',[1,0])]:
        other=deepcopy(kw);other[key]=value;assert digest(a)!=digest(input_identity(y,g,**other))
    for key in ['nodes','weights']:
        other=deepcopy(kw);other['quadrature'][key][0]+=1e-12;assert digest(a)!=digest(input_identity(y,g,**other))
    y[0,0]=1;assert digest(a)!=digest(input_identity(y,g,**kw))
    with pytest.raises(ValueError):input_identity(np.array([[np.nan,0]]),np.array(['R']),**kw)


@pytest.mark.parametrize('section,key',[('inputs','data_sha256'),('fit','loglik'),('engine','source_sha256')])
def test_incomplete_schema_is_rejected(section,key):
    c=context();del c[section][key]
    with pytest.raises(ValueError):make_receipt(c,{})


def test_dispatcher_rejects_stale_pair_before_using_numerical_values(monkeypatch):
    from core import joint_dif_boundary as boundary
    from core import joint_dif_receipt as receipt
    c0=context();c1=deepcopy(c0);c1['hypothesis']='H1'
    c1['fit']['loglik']=-2.;c1['fit']['n_parameters']=4
    r0=make_receipt(c0,{});r1=make_receipt(c1,{})
    monkeypatch.setattr(receipt,'engine_identity',lambda:deepcopy(c0['engine']))
    entry=dict(receipts=(r0,r1),error='',call_id=c0['call_id'],
               receipt_ids=('stale-h0','stale-h1'),current_engine=deepcopy(c0['engine']),
               current_fit_bindings=('stale-h0','stale-h1'))
    design=dict(scope=('R','F'),family='Uniform',item='M3',
                H0=([],[]),H1=([],['M3']))
    evidence,reason=boundary._v2_pair_evidence(
        entry,design,{'df':1,'LR':2.},'3PL',{})
    assert evidence is None and reason=='V2_CURRENT_CALL_BINDING'
