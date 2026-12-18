"""Design algebra and existing-library contracts; no simulated study."""
import io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
from core import generalizability_advanced as ga
from core.generalizability_designs import specification,structure,coefficient_row,presets

def fixture(spec,missing=False):
    plan=specification(spec);rows=[]
    # Expand parent tuples before their children; labels remain globally unique.
    remaining=set(plan['facets']);order=[]
    while remaining:
        ready=sorted(f for f in remaining if set(plan['parents'].get(f,[]))<=set(order))
        assert ready
        order.extend(ready);remaining-=set(ready)
    records=[{}]
    for f in order:
        n=4 if f=='p' else 3 if f in ('i','r')else 2
        records=[{**d,f:(':'.join(str(d[p])for p in plan['parents'].get(f,[]))+':'+str(k))if plan['parents'].get(f)else str(k)}
                 for d in records for k in range(n)]
    reps=3 if plan['replicated']else 1
    for record in records:
        for rep in range(reps):rows.append({**record,'_rep':rep})
    d=pd.DataFrame(rows)
    y=np.full(len(d),40.)
    for k,term in enumerate(plan['random_terms']):
        codes=pd.factorize(pd.MultiIndex.from_frame(d[term.split(':')]),sort=False)[0]
        effect=np.sin((codes+1)*2.41421356237+k)
        # Exact deterministic contrasts, not a simulated sample.
        smaller=[s for s in plan['random_terms']+plan['fixed_terms']if set(s.split(':'))<set(term.split(':'))]
        X=np.ones((len(d),1))
        for small in smaller:
            cc=pd.factorize(pd.MultiIndex.from_frame(d[small.split(':')]),sort=False)[0]
            X=np.column_stack((X,np.eye(int(cc.max())+1)[cc]))
        effect-=X@np.linalg.lstsq(X,effect,rcond=None)[0]
        if np.std(effect)>1e-12:effect/=np.std(effect)
        y+=(3/(1+.2*k))*effect
    if plan['fixed']:y+=2*pd.factorize(d[plan['fixed'][0]])[0]
    y+=.5*np.sin((np.arange(len(d))+1)*1.73205080757)
    d['score']=y;d=d.drop(columns='_rep')
    if missing:d=d.drop(index=[0,7]).reset_index(drop=True)
    return d

CASES={
 'crossed':dict(facets=['p','i']),
 'partial':dict(facets=['p','i']),
 'chain_i':presets('p:i:r'),
 'chain_r':presets('p:r:i'),
 'nested_i_cross_r':presets('(p:i) x r'),
 'nested_r_cross_i':presets('(p:r) x i'),
 'mixed':dict(facets=['p','i','r'],fixed=['i']),
 'multifacet':dict(facets=['p','i','r','s']),
}

@pytest.mark.parametrize('name',list(CASES))
def test_identification_and_no_hidden_component_removal(name):
    spec=CASES[name];d=fixture(spec,name=='partial')
    df,counts,info=structure(d,spec,{f:f for f in spec['facets']},'score')
    assert info['kernel_condition']<=1e10 and info['coefficients_admissible']
    assert ga.select_engine(d,spec,{f:f for f in spec['facets']},'score')=='REML'
    assert len(df)==len(d) and info['fixed_rank']==(3 if name=='mixed'else 1)

def test_explicit_nested_formula_mapping():
    assert specification(presets('p:i:r'))['random_terms']==['r','i:r','p:i:r']
    assert specification(presets('p:r:i'))['random_terms']==['i','i:r','p:i:r']
    assert set(specification(presets('(p:i) x r'))['random_terms'])=={'i','r','p:i','i:r','p:i:r'}
    with pytest.raises(ValueError):specification(dict(facets=['p','i'],parents={'p':['i'],'i':['p']}))
    with pytest.raises(ValueError):specification(dict(facets=['p','i'],parents={'i':['p']},fixed=['i']))
    spec=dict(facets=['p','i']);d=fixture(spec);d.i=d.p
    with pytest.raises(ValueError):structure(d,spec,{'p':'p','i':'i'},'score')

def test_mixed_fixed_averaging_and_nested_stratum_sem():
    spec=dict(facets=['p','i','r'],fixed=['i'])
    plan=specification(spec);v={x:1. for x in plan['source_facets']}
    tab=pd.DataFrame({'coefficient_variance':v})
    r=coefficient_row(tab,spec,dict(p=4,i=3,r=3))
    assert abs(r['universe']-(1+1/3))<1e-10
    assert abs(r['relative_error']-(1/3+1/9))<1e-10
    assert abs(r['absolute_error']-(2/3+2/9))<1e-10
    spec=presets('(p:i) x r');plan=specification(spec)
    v={name:1. for name in plan['source_facets']}
    r=coefficient_row(pd.DataFrame({'coefficient_variance':v}),spec,dict(p=4,i=3,r=3,rep=3))
    assert abs(r['universe']-1)<1e-10
    assert abs(r['relative_error']-(1/3+1/9))<1e-10
    assert abs(r['absolute_error']-(1+1/9))<1e-10
    assert abs(r['relative_sem']**2-r['relative_error'])<1e-10

def test_unreplicated_nested_object_error_is_not_invented():
    spec=dict(facets=['p','i','r'],parents={'p':['i'],'i':['r']})
    d=fixture(spec)
    _,_,info=structure(d,spec,{f:f for f in spec['facets']},'score')
    assert not info['coefficients_admissible']

def test_frozen_source_reversal_and_inventory():
    from validation.gtheory_advanced.archive import audit,ROOT
    audit(ROOT/'validation/gtheory_advanced/evidence.json')
    from tools.inventory_reproducible import inventory
    assert inventory()==json.loads((ROOT/'validation/REPRODUCIBLE_ANALYSIS_INVENTORY.json').read_text())
    from ui.i18n import t
    assert t('gtdesign.title','tr')!=t('gtdesign.title','en')


def test_original_inventory_multivariate_and_legacy_engines_byte_exact():
    import hashlib
    root=Path(__file__).resolve().parents[1]
    pins={"core/multivariate_reml.py":"4fd16c9d87ab838ddcad705759dbebc60c01181d","core/generalizability.py":"ab0cc5993cb3b60f3855eb233bdb10ecd4045668","validation/global_output_closure/MASTER_INVENTORY.json":"2761fcf27a47c685f4e0c6b3a1993ac847de4a1c","validation/global_output_closure/MASTER_EXPANDED_INVENTORY.json":"db1ab31bdbfd36090fdfcf5013c3d4687cfce889","validation/gtheory_advanced/evidence.json":"17f782e97a275ee932d06298b1fcd9ae814b5b7e"}
    for name,pin in pins.items():
        data=(root/name).read_bytes()
        if name=="validation/global_output_closure/MASTER_INVENTORY.json":
            from validation.global_output_closure.nrm_score_inventory import verify_transition
            data,_=verify_transition()
        assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==pin,name
