"""Exact cache equivalence and adversarial identities, never a model fit."""
from copy import deepcopy
import numpy as np
import pytest
from core.joint_dif_cache import exact_key,point_key
from core import joint_dif_receipt as r
from core.joint_dif_physical import GroupStencilKernel,InformationSession,PhysicalLikelihood
from tests.joint_receipt_cases import records,point
from tests.test_joint_receipt_information import context,facts

CASES=records()


@pytest.mark.parametrize('k',[47,79])
def test_cached_uncached_full_receipt_bytes_and_classification_identical(k):
    h1=point(k,CASES,small=True);h0=point(k+1,CASES,small=True);ctx=context()
    take=np.concatenate([np.flatnonzero(ctx['groups']==g)[:8] for g in ctx['original_levels']])
    ctx['responses']=ctx['responses'][take];ctx['groups']=ctx['groups'][take]
    outputs=[]
    for reuse in (False,True):
        session=r.DiagnosticSession(call_id='exact-equivalence',reuse=reuse)
        out=r.pair_receipts(h0,h1,family='Uniform',item='M3',facts0=facts(k+1),facts1=facts(k),context=ctx,session=session)
        outputs.append(out)
        a=session.fit_diagnostics(h0,hypothesis='H0');a['native']['metrics']['condition']='mutated'
        assert session.fit_diagnostics(h0,hypothesis='H0')['native']['metrics']['condition']!='mutated'
    assert [v._payload for v in outputs[0]]==[v._payload for v in outputs[1]]
    assert [r.diagnostic_reasons(v) for v in outputs[0]]==[r.diagnostic_reasons(v) for v in outputs[1]]
    assert not r.verify_binding(outputs[1][0],{k:v for k,v in outputs[1][1].document.items() if k in ('call_id','hypothesis','contrast','inputs','engine','fit','pair_binding','information_binding')})[0]


@pytest.mark.parametrize('k',[44,76])
@pytest.mark.parametrize('scheme',['native','common'])
def test_factor_reuse_is_bitwise_identical_for_both_full_stencils(k,scheme):
    f=point(k,CASES,small=True)
    for gi,ix in enumerate(f.maps):
        x=f.x[ix];values=[x.copy()]
        for step in (1e-4,5e-5):
            for i in range(len(x)):
                h=step*max(1.,abs(x[i]));direction=1 if x[i]+2*h<=f.bounds[ix[i],1] else -1
                for multiple in (1,2):
                    y=x.copy();y[i]+=direction*multiple*h
                    if f.bounds[ix[i],0]<=y[i]<=f.bounds[ix[i],1]:values.append(y)
        a=GroupStencilKernel(x,f.patterns[gi],f.counts[gi],f.model,scheme,f.n_quadpts,gi==0,reuse=False)
        b=GroupStencilKernel(x,f.patterns[gi],f.counts[gi],f.model,scheme,f.n_quadpts,gi==0,reuse=True)
        assert a.many(values).tobytes()==b.many(values).tobytes()


def test_collision_does_not_authorize_reuse(monkeypatch):
    f=point(47,CASES,small=True);s=r.DiagnosticSession(call_id='collision')
    monkeypatch.setattr(r,'digest',lambda *a:'same-digest')
    monkeypatch.setattr(r,'point_identity',lambda *a:'same-digest')
    old=s.evaluate(f,'native',hypothesis='H1');x=f.x.copy();x[0]+=1e-12
    new=s.evaluate(f,'native',x,hypothesis='H1')
    assert len(s._evaluations)==2 and old is not new
    assert exact_key(np.array([1],dtype='i8'))!=exact_key(np.array([1],dtype='f8'))
    assert exact_key(np.zeros((2,1)))!=exact_key(np.zeros((1,2)))
    assert exact_key(np.array(['a','b'],object))!=exact_key(np.array(['b','a'],object))


def test_full_keys_cover_domain_design_quadrature_and_input_mutations():
    f=point(47,CASES,small=True);key=point_key(f)
    for attr,change in [('x',lambda v:np.nextafter(v,np.inf)),('bounds',lambda v:v+.001),('n_quadpts',lambda v:201),
                        ('free_slopes',lambda v:('M3',)),('scope',lambda v:tuple(reversed(v))),('latent_sources',lambda v:v+.0001)]:
        a=deepcopy(f);setattr(a,attr,change(getattr(a,attr)));assert point_key(a)!=key
    a=deepcopy(f);a.originals=tuple(y.copy() for y in f.originals);a.originals[0][0,0]^=1;assert point_key(a)!=key


def test_call_hypothesis_and_source_identity_are_distinct():
    f=point(47,CASES,small=True);a=r.DiagnosticSession(call_id='one');b=r.DiagnosticSession(call_id='two')
    a.evaluate(f,'native',hypothesis='H0');a.evaluate(f,'native',hypothesis='H1');assert len(a._evaluations)==2
    assert not b._evaluations and a.info._groups is not b.info._groups
    p=InformationSession('one',identity={'source':'old'});q=InformationSession('one',identity={'source':'new'})
    assert p.identity!=q.identity


def test_source_cache_rereads_bytes_and_does_not_trust_digest_or_stat(monkeypatch,tmp_path):
    before=r.engine_identity();cache=r._ENGINE_CACHE
    assert r.engine_identity(reuse=False)==r.engine_identity(reuse=True)
    detached=r.engine_identity();detached['source_sha256'].clear();assert r.engine_identity()==before
    old=r.Path.read_bytes
    def changed(p):
        body=old(p)
        return body+b'\n# prospective mutation\n' if p.as_posix().endswith('/core/joint_dif_cache.py') else body
    monkeypatch.setattr(r.Path,'read_bytes',changed)
    after=r.engine_identity();assert after!=before and r._ENGINE_CACHE[0]!=cache[0]
    monkeypatch.setattr(r.Path,'read_bytes',old);assert r.engine_identity()==before


def test_warm_diagnostic_call_rejects_changed_engine(monkeypatch):
    s=r.DiagnosticSession(call_id='stale');old=deepcopy(s.engine);old['source_sha256']['core/joint_dif_cache.py']='changed'
    monkeypatch.setattr(r,'engine_identity',lambda **kw:old)
    with pytest.raises(ValueError,match='Source/runtime changed'):
        r.pair_receipts(point(48,CASES,small=True),point(47,CASES,small=True),family='Uniform',item='M3',facts0=facts(48),facts1=facts(47),context=context(),session=s)


def test_even_equal_source_digests_cannot_hide_changed_raw_source(monkeypatch):
    s=r.DiagnosticSession(call_id='source-collision')
    old=r.engine_identity
    def collision(**kw):
        result=old(**kw)
        r._ENGINE_CACHE=(('different-exact-source-bytes',),r._ENGINE_CACHE[1])
        return result
    monkeypatch.setattr(r,'engine_identity',collision)
    with pytest.raises(ValueError,match='Source/runtime changed'):
        r.pair_receipts(point(48,CASES,small=True),point(47,CASES,small=True),family='Uniform',item='M3',facts0=facts(48),facts1=facts(47),context=context(),session=s)
