"""Generate a source-bound V2 parity candidate; no fitting or response draws."""
import hashlib
import json
import os
from pathlib import Path

from core.joint_dif_parity import SCHEMA, manifest_id, verify_manifest
from core.joint_dif_receipt import engine_identity
from tests.joint_receipt_cases import records, point
from validation.boundary_cone.archive_arithmetic import calculate


ROOT = Path(__file__).resolve().parents[2]


def file_hash(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def prepare(folder):
    """Write exact physical points and Python results for independent R evaluation."""
    import numpy as np
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    cases = records(); payload=[]
    for row in range(44,108):
        physical=point(row,cases); result=physical.kkt(scheme='common'); groups=[]
        for gi,ix in enumerate(physical.maps):
            th,w,lw=physical.quadrature_arrays(scheme='common')[gi]
            mu,sd=(0.,1.) if gi==0 else physical.x[ix[-2:]]
            groups.append(dict(ix=(ix+1).tolist(),patterns=physical.patterns[gi].astype(int).tolist(),
                               counts=physical.counts[gi].tolist(),theta=th.tolist(),
                               log_weights=lw.tolist(),z=((th-mu)/sd).tolist(),reference=gi==0))
        lower=np.where(np.isfinite(physical.bounds[:,0]),physical.bounds[:,0],-1e300)
        upper=np.where(np.isfinite(physical.bounds[:,1]),physical.bounds[:,1],1e300)
        payload.append(dict(row=row,model=physical.model,x=physical.x.tolist(),lower=lower.tolist(),upper=upper.tolist(),
                            n=physical.n,groups=groups,python_loglik=result['loglik'],python_kkt=result['kkt_physical_per_person']))
    (folder/'PARITY_INPUT.json').write_text(json.dumps(payload,separators=(',',':'))+'\n',encoding='utf-8')
    return payload


def generate(folder):
    folder=Path(folder)
    source=json.loads((folder/'PARITY_INPUT.json').read_text(encoding='utf-8'))
    evaluated=json.loads((folder/'PARITY_R.json').read_text(encoding='utf-8'))
    if [x['row'] for x in source] != [x['row'] for x in evaluated]:raise AssertionError('R parity row roster differs')
    try:
        evaluated=[dict(x,loglik=float(x['loglik']),kkt=float(x['kkt'])) for x in evaluated]
    except (KeyError,TypeError,ValueError) as exc:
        raise AssertionError('R parity output is not numeric') from exc
    if not all(__import__('math').isfinite(x[k]) for x in evaluated for k in ('loglik','kkt')):
        raise AssertionError('R parity output contains non-finite values')
    byrow={x['row']:x for x in evaluated}
    loglik=max(abs(a['python_loglik']-b['loglik']) for a,b in zip(source,evaluated))
    kkt=max(abs(a['python_kkt']-b['kkt']) for a,b in zip(source,evaluated))
    arithmetic,summary=calculate();lr=[]
    for row in arithmetic.itertuples():
        py=2*(source[row.H1-44]['python_loglik']-source[row.H0-44]['python_loglik'])
        rr=2*(byrow[row.H1]['loglik']-byrow[row.H0]['loglik']);lr.append(abs(py-rr))
    crosscheck=json.loads((ROOT/'validation/evidence/joint_dif_pointwise/ARITHMETIC_CROSSCHECK.json').read_text(encoding='utf-8'))
    probability=float(max(crosscheck['maximum_p_difference'],crosscheck['maximum_holm_difference'],crosscheck['maximum_critical_difference']))
    engine=engine_identity(reuse=False);engine.pop('parity_manifest_id',None)
    payload={'schema':SCHEMA,'status':'PASS',
      'runtime':{k:engine[k] for k in ('python','python_build','numpy','scipy','mirt','pandas','platform')},
      'package_records':engine['package_records'],'source_sha256':engine['source_sha256'],
      'limits':dict(maximum_probability_difference=1e-12,maximum_loglik_difference=1e-8,maximum_LR_difference=1e-7,maximum_kkt_per_person_difference=1e-5),
      'evidence':dict(references=64,arithmetic_rows=48,critical_roots=18,r_runtime={'R':'4.6.1','mirt':'1.48'},
        maximum_probability_difference=probability,maximum_loglik_difference=float(loglik),maximum_LR_difference=float(max(lr)),
        maximum_kkt_per_person_difference=float(kkt),frozen_r_sources={
          '3PL':file_hash('validation/evidence/recovery_v4/phaseA/A_3PL_rows_rebuilt.csv'),
          '4PL':file_hash('validation/evidence/python_mirt_dif_joint_305/v3/4PL/v3_4PL_rows.csv'),
          'arithmetic':file_hash('validation/evidence/joint_dif_pointwise/ARITHMETIC_CROSSCHECK.json')},
        same_point_r_output_sha256=hashlib.sha256((folder/'PARITY_R.json').read_bytes()).hexdigest()),
      'ci_provenance':dict(workflow=os.environ.get('GITHUB_WORKFLOW','LOCAL_CANDIDATE_NOT_CERTIFICATE'),run_id=os.environ.get('GITHUB_RUN_ID',''),
        run_attempt=os.environ.get('GITHUB_RUN_ATTEMPT',''),source_sha=os.environ.get('GITHUB_SHA',''),
        artifact_digest=os.environ.get('PARITY_ARTIFACT_DIGEST','recorded-after-upload'))}
    payload['manifest_id']=manifest_id(payload)
    for name in ('maximum_probability_difference','maximum_loglik_difference','maximum_LR_difference','maximum_kkt_per_person_difference'):
        if payload['evidence'][name]>payload['limits'][name]:raise AssertionError(f'same-point Python-R parity limit failed: {name}')
    if os.environ.get('GITHUB_ACTIONS')=='true' and verify_manifest(dict(engine,parity_manifest_id=None),payload)!=payload['manifest_id']:
        raise AssertionError('generated parity manifest does not verify')
    (folder/'PARITY_MANIFEST.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(payload['manifest_id']);return payload


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','finalize'));p.add_argument('folder')
    a=p.parse_args();prepare(a.folder) if a.action=='prepare' else generate(a.folder)
