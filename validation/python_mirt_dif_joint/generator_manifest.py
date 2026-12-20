"""Deterministic reconstruction from committed blobs. No RNG or estimator calls."""
import copy
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_COMMIT = '52fead13b50d1028c2362cc100d9f2302655a6e8'
RSM_BLOB = '02d50fd3478559f19842bdb636cb2dee372d19f2'
BASE = 'validation/evidence/python_mirt_dif_joint_305/'
PROTOCOL = 'validation/python_mirt_dif_joint/INFERENCE_PILOT_PROTOCOL.json'


def serialized_vector(values):
    """ASCII compact JSON, Python 3.12 float repr, no whitespace or trailing LF."""
    return json.dumps(values, ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode('ascii')


def vector_hash(values):
    return hashlib.sha256(serialized_vector(values)).hexdigest()


def committed(path):
    return subprocess.check_output(['git', 'show', SOURCE_COMMIT+':'+path], cwd=ROOT)


def blob_hash(raw):
    return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()


def build_manifest():
    sources = {}
    def load(path, kind='json'):
        raw = committed(path)
        sources[path] = dict(git_blob_sha1=blob_hash(raw), sha256=hashlib.sha256(raw).hexdigest())
        if kind == 'json': return json.loads(raw)
        if kind == 'csv': return list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
        return raw.decode('utf-8')
    protocol = load(PROTOCOL)
    design = load('validation/python_mirt_dif_joint/PROTOCOL.json')
    fits = load(BASE+'baseline/python_fits.csv', 'csv')
    coefficients = load(BASE+'baseline/python_coefficients.json')
    binary = load(BASE+'baseline/data_binary.csv', 'csv')
    ordinal = load(BASE+'baseline/data_ordinal.csv', 'csv')
    rsm_rows = load(BASE+'v3/RSM/rsm_python.json')
    identification = load(BASE+'v3/RSM/rsm_identification.json')
    rsm_source = load('core/python_mirt_dif_rsm.py', 'text')
    load('validation/python_mirt_dif_joint/v3_rsm.py', 'text')
    assert sources[BASE+'v3/RSM/rsm_python.json']['git_blob_sha1'] == RSM_BLOB
    result = dict(schema_version=1, source_commit=SOURCE_COMMIT,
                  purpose='Prospective generator freeze only; no stochastic draw, fit or certification',
                  serialization='ASCII compact JSON numeric array; Python 3.12 float repr; separators comma/colon; allow_nan=False; no trailing LF',
                  group_order=['reference','F0','F1'], source_group_mapping={'R':'reference','F0':'F0','F1':'F1'},
                  generator_group_labels=['R','F0','F1'],
                  group_semantics='New independent groups; archived respondent allocation is not reused. Archive reference coefficients are copied to every DGM group before cell transformations. Archived focal coefficients and latent distributions are not DGM truth.',
                  aliases={'Rasch':'1PL'}, models={}, cells=copy.deepcopy(protocol['cells']))
    for model in protocol['scope']['models']:
        fixture = 'binary' if model in ('1PL','2PL') else 'ordinal'
        items = design['fixtures'][fixture]['items']
        studied = design['fixtures'][fixture]['studied']
        observed_header = [k for k in (binary if fixture=='binary' else ordinal)[0] if k!='G3']
        assert observed_header == items
        entry = dict(fixture=fixture, item_order=items, studied_items=studied,
                     anchors=[i for i in items if i not in studied],
                     N5_anchors=items[:2], category_codes=list(range(2 if fixture=='binary' else 4)),
                     category_convention='Ordered scores, baseline category 0; no collapse or relabeling',
                     families=protocol['families'][model], reference_mean=0., reference_variance=1.)
        params = []
        if model != 'RSM':
            row = next(i for i,r in enumerate(fits) if r['Model']==model)
            assert fits[row]['Groups']=='reference | F0 | F1'
            ref = coefficients[row]['reference']
            assert ref['mean']==0. and ref['var']==1. and len(ref['items'])==len(items)
            for name,q in zip(items,ref['items']):
                a = q['discrimination'][0]
                if model in ('1PL','PCM'): assert a==1.
                p = dict(item=name, a=a)
                if fixture=='binary': p['b']=q['difficulty'][0]
                else: p['thresholds' if model=='GRM' else 'steps']=q['thresholds' if model=='GRM' else 'steps']
                params.append(p)
            entry.update(source_path=BASE+'baseline/python_coefficients.json', source_row=row,
                         source_group='reference', selection='First archived Python fit for the model, as registered; no likelihood selection')
        else:
            matches = [r for r in rsm_rows if r['row']==0]
            assert len(matches)==1
            r = matches[0]; keys = [tuple(k) for k in r['keys']]
            assert len(keys)==len(set(keys))==len(r['x'])==r['parameters']==18
            slots = dict(zip(keys,r['x']))
            assert r['scope']==['reference','F0','F1'] and r['free']==['M07','M08']==studied
            expected = []
            for g in r['scope']:
                for j,name in enumerate(items):
                    key=('b',str(j),g if name in studied else '*')
                    if key not in expected: expected.append(key)
            expected += [('tau','2'),('tau','3'),('mu','F0'),('sd','F0'),('mu','F1'),('sd','F1')]
            assert keys==expected and ('tau','1') not in slots
            assert identification['identified'] and identification['free_parameters']==identification['rank_with_origin']==18
            assert identification['columns_with_tau1_free']==19 and identification['rank_with_tau1_free']==18
            # These fixed constants are part of the committed serialization schema,
            # not inferred from fitted focal means or from a likelihood optimum.
            assert 'if gi else (0.0, 1.0)' in rsm_source
            assert 'def tau(self, x): return np.r_[0.0, x[self.step]]' in rsm_source
            for j,name in enumerate(items):
                params.append(dict(item=name,a=1.,b=slots[('b',str(j),'reference' if name in studied else '*')]))
            entry.update(source_path=BASE+'v3/RSM/rsm_python.json',source_git_blob=RSM_BLOB,source_row=0,
                         source_group='reference', source_scope=r['scope'],
                         selection='Owner-designated row 0; joint G=3 H1 with both studied locations free. No averaging or likelihood ranking.',
                         excluded_rows={'1':'Only M08 is free; H0 constrains M07. Not the designated joint H1.',
                                        '2':'Only M07 is free; H0 constrains M08. Not the designated joint H1.'},
                         source_parameter_order=r['keys'],source_coefficient_vector=r['x'],
                         source_coefficient_vector_sha256=vector_hash(r['x']),
                         global_steps=[0.,slots[('tau','2')],slots[('tau','3')]],
                         semantics_proof={'G':3,'both_studied_free':True,'anchors_shared_single_slot':True,
                                          'reference_N01':'No reference mu/sd slots; schema fixes (0,1)',
                                          'global_steps':'Exactly one tau2/tau3 block; schema prepends fixed tau1=0',
                                          'rank':18,'source_schema':'core/python_mirt_dif_rsm.py'})
        entry['reference_items'] = params
        order, values = [], []
        for p in params:
            for key,value in p.items():
                if key=='item': continue
                for k,v in enumerate(value if isinstance(value,list) else [value]):
                    order.append([p['item'],key,k]); values.append(v)
        if model=='RSM':
            for k,v in enumerate(entry['global_steps'],1): order.append(['global','tau',k]); values.append(v)
        order += [['reference','mean',0],['reference','variance',0]]; values += [0.,1.]
        entry.update(coefficient_order=order,coefficient_vector=values,coefficient_vector_sha256=vector_hash(values))
        entry['probability_convention'] = ('P(Y=1)=logistic(a*(theta-b)); c=0,u=1' if fixture=='binary' else
                                          'P(Y>=k)=logistic(a*(theta-threshold[k])); category probabilities by differences' if model=='GRM' else
                                          'eta[k]=a*(k*theta-sum(steps[1:k])); eta[0]=0; softmax' if model in ('PCM','GPCM') else
                                          'eta[k]=k*(theta-b)-sum(tau[1:k]); eta[0]=0; softmax; unit slopes')
        entry['cell_transformations'] = {}
        for cell,spec in protocol['cells'].items():
            if model not in spec.get('models',protocol['scope']['models']): continue
            group_params={g:copy.deepcopy(params) for g in result['group_order']}
            for p in group_params['F1']:
                shift = .5 if cell=='N6' and p['item']==items[0] else .6 if cell=='P1' and p['item'] in studied else 0.
                if shift:
                    key='thresholds' if model=='GRM' else 'steps' if model in ('PCM','GPCM') else 'b'
                    p[key]=[v+shift for v in p[key]] if isinstance(p[key],list) else p[key]+shift
            if cell=='P2':
                for g,par in group_params.items():
                    for p in par:
                        if p['item'] in studied: p['a']=1.6 if g=='F1' else 1.
            entry['cell_transformations'][cell]=dict(group_items=group_params,
                global_steps=entry.get('global_steps'), anchors=items[:2] if cell=='N5' else entry['anchors'],
                free_nuisance_items=[i for i in items if i not in (items[:2] if cell=='N5' else entry['anchors'])],
                latent_truth={g:dict(N=spec['sizes'][i],mean=spec['means'][i],variance=spec['variances'][i]) for i,g in enumerate(result['group_order'])})
        result['models'][model]=entry
    result['sources']=sources
    result['seed_rule']=protocol['generator']['seed']
    result['protocol_sha256']=sources[PROTOCOL]['sha256']
    return result


if __name__=='__main__':
    print(json.dumps(build_manifest(),ensure_ascii=True,allow_nan=False,sort_keys=True,indent=2))
