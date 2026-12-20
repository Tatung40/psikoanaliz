"""Committed-source reconstruction only: no draw, random generator or fit."""
import hashlib
import json
from pathlib import Path

import numpy as np

from validation.python_mirt_dif_joint.generator_manifest import build_manifest, committed, PROTOCOL, BASE

MANIFEST = Path('validation/python_mirt_dif_joint/GENERATOR_MANIFEST.json')


def test_exact_manifest_reconstruction_and_source_blob_hashes():
    frozen = json.loads(MANIFEST.read_text(encoding='utf-8'))
    assert build_manifest() == frozen
    for name, expected in frozen['sources'].items():
        raw = committed(name)
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == expected['git_blob_sha1']
        assert hashlib.sha256(raw).hexdigest() == expected['sha256']
    assert frozen['protocol_sha256'] == hashlib.sha256(committed(PROTOCOL)).hexdigest()
    assert frozen['group_order'] == ['reference','F0','F1']
    assert frozen['source_group_mapping'] == {'R':'reference','F0':'F0','F1':'F1'}


def test_rsm_row_zero_metadata_and_independent_slot_reconstruction():
    from core.python_mirt_dif_rsm import RSMLikelihood
    frozen = json.loads(MANIFEST.read_text(encoding='utf-8'))['models']['RSM']
    rows = json.loads(committed(BASE+'v3/RSM/rsm_python.json'))
    row = next(r for r in rows if r['row']==0)
    assert row['scope'] == ['reference','F0','F1'] and row['free'] == ['M07','M08']
    assert frozen['source_git_blob'] == '02d50fd3478559f19842bdb636cb2dee372d19f2'
    assert frozen['source_row'] == 0 and frozen['source_parameter_order'] == row['keys']
    schema = Path('core/python_mirt_dif_rsm.py').read_bytes().replace(b'\r\n',b'\n')
    assert schema == committed('core/python_mirt_dif_rsm.py')
    assert frozen['source_coefficient_vector'] == row['x']
    assert frozen['anchors'] == ['M01','M02','M03','M04','M05','M06']
    assert frozen['studied_items'] == ['M07','M08']
    # A small deterministic complete response array only instantiates the schema.
    # It neither fits nor draws. The item/group slot map is independently rebuilt.
    y = np.tile(np.arange(4)[:,None],(3,8)); g = np.repeat(row['scope'],4)
    likelihood = RSMLikelihood(y,g,row['scope'],{6,7},4)
    assert [[str(v) for v in key] for key in likelihood.keys] == row['keys']
    x = np.array(row['x'])
    for j in range(6):
        assert len({likelihood.loc[group,j] for group in row['scope']}) == 1
    for j in (6,7):
        assert len({likelihood.loc[group,j] for group in row['scope']}) == 3
    assert len(likelihood.keys) == row['parameters'] == 18
    assert 'reference' not in likelihood.lat
    assert np.array_equal(likelihood.tau(x), frozen['global_steps']) and likelihood.tau(x)[0] == 0.
    calls=[]; original=likelihood.nodes
    def record_nodes(mu,sd):
        calls.append((mu,sd)); return original(mu,sd)
    likelihood.nodes=record_nodes
    likelihood(x)  # deterministic evaluation verifies the fixed reference branch
    assert calls[0] == (0.,1.)
    slots = dict(zip(map(tuple,row['keys']),row['x']))
    for j, p in enumerate(frozen['reference_items']):
        assert p['a']==1. and p['b']==slots[('b',str(j),'reference' if j>=6 else '*')]
    assert frozen['reference_mean']==0. and frozen['reference_variance']==1.
    for n,free in [(1,['M08']),(2,['M07'])]:
        assert next(r for r in rows if r['row']==n)['free']==free
        assert str(n) in frozen['excluded_rows']


def test_serialized_coefficient_vectors_have_exact_order_and_hash():
    frozen=json.loads(MANIFEST.read_text(encoding='utf-8'))
    for model,entry in frozen['models'].items():
        assert len(entry['coefficient_order'])==len(entry['coefficient_vector'])
        raw=json.dumps(entry['coefficient_vector'],ensure_ascii=True,allow_nan=False,separators=(',',':')).encode('ascii')
        assert hashlib.sha256(raw).hexdigest()==entry['coefficient_vector_sha256']
    r=frozen['models']['RSM']
    raw=json.dumps(r['source_coefficient_vector'],ensure_ascii=True,allow_nan=False,separators=(',',':')).encode('ascii')
    assert hashlib.sha256(raw).hexdigest()==r['source_coefficient_vector_sha256']
    assert r['coefficient_vector_sha256']=='c798bce59650a2f6f5ce1cf0ee5a17762a7f8c1cb9336129cb1271dc7fde0358'


def test_source_rows_categories_anchors_and_registered_transformations():
    m=json.loads(MANIFEST.read_text(encoding='utf-8'))
    assert {k:v['source_row'] for k,v in m['models'].items()} == {'1PL':0,'2PL':12,'GRM':108,'PCM':140,'GPCM':152,'RSM':0}
    for model,e in m['models'].items():
        assert e['category_codes']==list(range(2 if model in ('1PL','2PL') else 4))
        cells=e['cell_transformations']; assert cells['N5']['anchors']==e['item_order'][:2]
        assert cells['N1']['group_items']['reference']==cells['N1']['group_items']['F1']==e['reference_items']
        for i,p in enumerate(e['reference_items']):
            shifted=cells['P1']['group_items']['F1'][i]
            key='thresholds' if model=='GRM' else 'steps' if model in ('PCM','GPCM') else 'b'
            expected=np.asarray(p[key]) + (.6 if p['item'] in e['studied_items'] else 0.)
            assert np.array_equal(np.asarray(shifted[key]),expected)
            assert cells['P1']['group_items']['reference'][i]==p
            stress=cells['N6']['group_items']['F1'][i]
            assert np.array_equal(np.asarray(stress[key]),np.asarray(p[key])+(.5 if i==0 else 0.))
        if model in ('2PL','GRM','GPCM'):
            for group, pars in cells['P2']['group_items'].items():
                for i,p in enumerate(pars):
                    if p['item'] in e['studied_items']: assert p['a']==(1.6 if group=='F1' else 1.)
        else: assert 'P2' not in cells
        if model=='RSM':
            assert all(c['global_steps']==e['global_steps'] for c in cells.values())
        for c in cells.values(): assert c['latent_truth']['reference']['mean']==0 and c['latent_truth']['reference']['variance']==1
