"""Certificate identity tests only; no model fit or R invocation."""
from copy import deepcopy

from core.joint_dif_parity import SCHEMA, manifest_id, verify_manifest
from core.joint_dif_receipt import engine_identity


def engine():
    return dict(python='3.11.0',python_build='build-id',numpy='2',scipy='1',mirt='1.2.0',pandas='2',platform='linux',
                package_records={'mirt':'a'},source_sha256={'core/a.py':'b'},parity_manifest_id=None)


def manifest(e):
    p=dict(schema=SCHEMA,status='PASS',runtime={k:e[k] for k in ('python','python_build','numpy','scipy','mirt','pandas','platform')},
           package_records=e['package_records'],source_sha256=e['source_sha256'],
           limits=dict(maximum_probability_difference=1e-12,maximum_loglik_difference=1e-8,
                       maximum_LR_difference=1e-7,maximum_kkt_per_person_difference=1e-5),
           evidence=dict(references=64,arithmetic_rows=48,critical_roots=18,r_runtime={'R':'4.6.1','mirt':'1.48'},
                         maximum_probability_difference=0.,maximum_loglik_difference=0.,maximum_LR_difference=0.,
                         maximum_kkt_per_person_difference=0.),
           ci_provenance=dict(workflow='joint',run_id='1',run_attempt='1',source_sha='a'*40,artifact_digest='b'*64))
    p['manifest_id']=manifest_id(p);return p


def test_exact_certificate_verifies_and_any_identity_change_refuses():
    e=engine();p=manifest(e);assert verify_manifest(e,p)==p['manifest_id']
    changes=[('source_sha256',{'core/a.py':'changed'}),('package_records',{'mirt':'changed'}),
             ('platform','other-platform'),('python_build','other-build'),('status','FAIL')]
    for key,value in changes:
        q=deepcopy(p)
        if key in ('platform','python_build'):q['runtime'][key]=value
        else:q[key]=value
        q['manifest_id']=manifest_id(q);assert verify_manifest(e,q) is None
    q=deepcopy(p);q['evidence']['maximum_loglik_difference']=2e-8;q['manifest_id']=manifest_id(q)
    assert verify_manifest(e,q) is None
    q=deepcopy(p);q['manifest_id']='0'*64;assert verify_manifest(e,q) is None


def test_current_engine_binds_protocol_amendment_and_has_no_inferred_certificate(monkeypatch,tmp_path):
    from core import joint_dif_parity as parity
    monkeypatch.setattr(parity,'MANIFEST',tmp_path/'missing.json')
    e=engine_identity(reuse=False)
    assert e['parity_manifest_id'] is None
    assert 'validation/boundary_cone/POINTWISE_BOUND_PROTOCOL_V2_AMENDMENT_1.md' in e['source_sha256']

