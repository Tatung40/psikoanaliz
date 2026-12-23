"""Exact charts, feasible full stencils and Schur complements; no fitted data."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from core.joint_dif_physical import *
from core.joint_dif_receipt import *
from tests.joint_receipt_cases import records,point,BASE,E

CASES=records()
INFORMATION_RECONCILIATION=[]
ARCHIVE_INFORMATION=InformationSession('64-original-point-regression')


def contrasts():
    rows=[]
    for model,p in [('3PL',E/'recovery_v4/phaseA/A_3PL_lr_rebuilt.csv'),('4PL',E/'recovery_v6/recovery/lr_rebuilt.csv')]:
        for r in pd.read_csv(p).itertuples():rows.append((model,int(r.H0),int(r.H1),r.Family,r.Item))
    return rows


@pytest.mark.parametrize('model,k0,k1,family,item',contrasts())
def test_all_registered_maps_and_embedded_objectives(model,k0,k1,family,item):
    a,b=point(k0,CASES),point(k1,CASES);c=embedded_h0_chart(a,b,family,item)
    assert c['m']==(12 if model=='3PL' else 24) and len(c['gamma'])==c['m']
    assert c['residual_dimension']==c['d']+c['m'] and c['d']==CASES[k1]['parameters']-CASES[k0]['parameters']
    assert np.linalg.matrix_rank(c['transform'])==b.n_parameters
    for scheme in ('native','common'):assert abs(a.value_score(scheme=scheme)[0]-b.value_score(c['embedded'],scheme)[0])<=1e-8


def test_schur_uses_cross_information_and_linear_null_chart(monkeypatch):
    a,b=point(45,CASES,small=True),point(44,CASES,small=True);c=embedded_h0_chart(a,b,'Omnibus','M3');N=b.n_parameters;p=c['residual_dimension'];T=c['transform']
    # Deterministic algebra, not estimated or injected production information.
    A=np.eye(N)*2+np.ones((N,N))*.01
    r=efficient_residual((A,A),c);J=T.T@A@T
    expected=J[:p,:p]-J[:p,p:]@np.linalg.solve(J[p:,p:],J[p:,:p])
    assert np.allclose(r['matrices'][1],expected) and not np.allclose(expected,J[:p,:p])
    assert r['dimension']==16 and r['metrics']['regular']
    monkeypatch.setattr(np.linalg,'inv',lambda *a,**k:(_ for _ in ()).throw(AssertionError('No inverse')))
    monkeypatch.setattr(np.linalg,'pinv',lambda *a,**k:(_ for _ in ()).throw(AssertionError('No pseudoinverse')))
    assert efficient_residual((A,A),c)['metrics']['regular']
    for bad in [np.zeros((N,N)),-np.eye(N),np.full((N,N),np.nan)]:
        with pytest.raises(ValueError):efficient_residual((bad,bad),c)
    with pytest.raises(ValueError):efficient_residual((A[:p,:p],A[:p,:p]),c)
    with pytest.raises(ValueError):efficient_residual((A,A),c,scope='OBSERVED_HESSIAN')
    wrong=dict(c,residual_dimension=p-1)
    with pytest.raises(ValueError):efficient_residual((A,A),wrong)


def test_coarse_information_must_be_regular_independently_of_fine_stencil():
    coarse=np.array([[1.,1.0002],[1.0002,1.]])
    fine=np.array([[1.,.9998],[.9998,1.]])
    r=information_metrics((coarse,fine))
    assert r['lambda_min']>0 and r['condition']<1e8 and r['stability']<=.001
    assert r['lambda_min_coarse']<0 and r['condition_coarse'] is None
    assert not r['regular']


@pytest.mark.parametrize('k',[44,76])
def test_group_factorization_matches_independent_full_objective_stencil(k):
    f=point(k,CASES,small=True);s=InformationSession('factorization-test')
    A=s.information(f,'common');B=finite_information(lambda x:f.value_score(x,'common'),f.x,f.bounds)
    for a,b in zip(A,B):assert np.max(np.abs(a-b))<=1e-5
    assert np.count_nonzero(A[1]-np.diag(np.diag(A[1])))>100
    # Cache is local and byte-sensitive; no information is borrowed after a point change.
    count=len(s._groups);s.information(f,'common');assert len(s._groups)==count
    x=f.x.copy();x[0]+=1e-12;s.group_blocks(f,'common',x);assert len(s._groups)>count


def test_one_sided_faces_retained_in_full_information():
    f=point(76,CASES,small=True);x=f.x.copy()
    for i,k in enumerate(f.keys):
        if k[0]=='c':x[i]=0.
        if k[0]=='u':x[i]=1.
    H=finite_information(lambda v:f.value_score(v,'native'),x,f.bounds)
    assert H[0].shape==(f.n_parameters,f.n_parameters) and np.isfinite(H).all()
    assert len([k for k in f.keys if k[0] in ('c','u')])==24
    assert np.max(np.abs(H[1][:,[i for i,k in enumerate(f.keys) if k[0]=='c']]))>0


def test_H0_H1_mismatch_and_negative_LR_never_clipped():
    a,b=point(45,CASES,small=True),point(44,CASES,small=True)
    b.n_quadpts=201
    with pytest.raises(ValueError):embedded_h0_chart(a,b,'Omnibus','M3')
    b.n_quadpts=61;bad=dict(zip(b.scope,b.originals));bad[b.scope[0]]=bad[b.scope[0]].copy();bad[b.scope[0]][0,0]^=1
    other=PhysicalLikelihood(b.model,bad,CASES[44]['coefficients'],b.scope,b.names,b.free_slopes,b.free_intercepts,61)
    with pytest.raises(ValueError):embedded_h0_chart(a,other,'Omnibus','M3')


def facts(k):
    r=CASES[k]
    return dict(loglik=float(r['native_loglik']),n_parameters=r['parameters'],converged=r['converged'],iterations=r['iterations'],optimizer_termination={'reported_converged':r['converged'],'message':None},start_policy='recorded default cold start; no fit in this test')


def context():
    d=pd.read_csv(BASE/'data_binary.csv');items=[f'M{i}' for i in range(1,13)]
    return dict(responses=d[items].to_numpy(int),groups=d.G3.to_numpy(),item_order=items,original_levels=['R','F0','F1'],canonical_levels=['reference','F0','F1'],category_labels=[0,1],anchor_map={i:['reference','F0','F1'] for i in items if i not in ('M3','M7')})


def test_fresh_producer_creates_bound_receipts_but_does_not_release_inference():
    a,b=point(45,CASES),point(44,CASES);s=DiagnosticSession(call_id='archived-point-engineering')
    out=pair_receipts(a,b,family='Omnibus',item='M3',facts0=facts(45),facts1=facts(44),context=context(),session=s)
    assert len(out)==2 and out[0].document['hypothesis']=='H0' and out[1].document['hypothesis']=='H1'
    assert out[0].document['pair_binding']==out[1].document['pair_binding']
    for r in out:
        d=r.document['diagnostics'];assert d['residual_dimension']==16 and d['score_scale']=='physical'
        assert d['information_binding']==r.document['information_binding']
        reasons=diagnostic_reasons(r)
        assert {'INFORMATION_residual','RESIDUAL_INFORMATION_OR_STABILITY'} & set(reasons)
        assert public_inference(r)['p'] is None and public_inference(r)['Holm'] is None
        changed=r.document;changed['diagnostics']['information_binding']='another-H0'
        raw=packed(changed);bad_receipt=Receipt(raw,hashlib.sha256(raw).hexdigest())
        assert 'INFORMATION_POINT' in diagnostic_reasons(bad_receipt)
        changed=r.document;changed['diagnostics']['score_scale']='logit'
        raw=packed(changed);bad_receipt=Receipt(raw,hashlib.sha256(raw).hexdigest())
        assert 'PHYSICAL_SCALE' in diagnostic_reasons(bad_receipt)
        changed=r.document;changed['fit']['genuine_faces']=[[0,'g=.5']]
        raw=packed(changed);bad_receipt=Receipt(raw,hashlib.sha256(raw).hexdigest())
        assert 'GENUINE_FACE_MAPPING' in diagnostic_reasons(bad_receipt)
    bad=facts(44);bad['loglik']=facts(45)['loglik']-1e-12
    with pytest.raises(ValueError):pair_receipts(a,b,family='Omnibus',item='M3',facts0=facts(45),facts1=bad,context=context(),session=s)


@pytest.mark.parametrize('k',list(range(44,108)))
def test_64_archived_common_information_values_keep_their_original_scope(k):
    f=point(k,CASES);mats=ARCHIVE_INFORMATION.information(f,'common');x=f.x
    ix=np.flatnonzero((np.abs(x-f.bounds[:,0])>1e-6)&(np.abs(f.bounds[:,1]-x)>1e-6))
    face=tuple(M[np.ix_(ix,ix)] for M in mats);r=information_metrics(face);e=CASES[k]['expected']
    assert r['lambda_min']>0 and r['condition']<=1e8 and r['stability']<=.001
    np.testing.assert_allclose(r['lambda_min'],e.lambda_min_common_python,rtol=1e-5,atol=1e-7)
    np.testing.assert_allclose(r['condition'],e.condition_common_python,rtol=1e-5,atol=1e-7)
    INFORMATION_RECONCILIATION.append(dict(row=k,lambda_difference=abs(r['lambda_min']-e.lambda_min_common_python),
        condition_relative_difference=abs(r['condition']-e.condition_common_python)/e.condition_common_python))


@pytest.mark.parametrize('model,k',[('3PL',44),('4PL',76)])
@pytest.mark.parametrize('scheme',['native','common'])
def test_batched_scores_equal_unbatched_physical_scores(model,k,scheme):
    f=point(k,CASES,small=True)
    for gi,ix in enumerate(f.maps):
        x=f.x[ix];fn=GroupStencilKernel(x,f.patterns[gi],f.counts[gi],model,scheme,f.n_quadpts,gi==0)
        values=[x.copy()]
        for i in range(len(x)):
            y=x.copy();h=1e-5;lo,hi=f.bounds[ix[i]];y[i]+=h if y[i]+h<=hi else -h
            values.append(y)
        batched=fn.many(values)
        expected=np.array([fn(v)[1] for v in values])
        np.testing.assert_allclose(batched,expected,atol=1e-9,rtol=1e-10)