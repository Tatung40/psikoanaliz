"""Validation-only checks. No data generation, calibration or promotion."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from validation.non_dif_35.coverage import admission, gate
from validation.non_dif_35.kernel import Objective, prepare
from validation.non_dif_35.meter import check
from validation.non_dif_35.patterns import truth

HERE=Path(__file__).resolve().parents[1]/"validation"/"non_dif_35"


def test_exact_baseline_and_reconciliation():
    check()
    base=json.loads((HERE/'baseline.json').read_text())
    assert base["base"]=="c81ec1e4304fae975b91d2b91ee7c3bf52eeb54b"
    with (HERE.parent/'global_output_closure/MASTER_INVENTORY.csv').open(encoding="utf8") as f:
        ids={row["stable_cell_id"]:[row["cell_id"],row["after"]] for row in csv.DictReader(f)}
    assert len(ids)==699
    assert Counter(row[0] for row in base['records'].values())==dict(A=10,B=4,C1=13,C2=8)
    assert all(ids[key]==row[1:] for key,row in base['records'].items())


@pytest.mark.parametrize("k,penalty",[(3,False),(3,True),(4,False),(4,True)])
def test_full_louis_and_expanded_physical_scores(k,penalty):
    x=np.array([[1,np.nan],[1,0],[0,1],[1,0],[0,0],[1,1],[1,np.nan]])
    v=np.array([1.1,1.9,-.6,.3,.1,.25,.9,.8])[:2*k]
    f=Objective(x,k,penalty)
    expected=f.value(v)
    for rows in (x,x[::-1]):
        direct=Objective(rows,k,penalty,count=False).value(v)
        for a,b in zip(expected,direct):
            np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-12)
    eye=np.eye(len(v))
    for i,h in enumerate(eye*1e-5):
        l,r=f.value(v-h),f.value(v+h)
        assert (sum(r[:2])-sum(l[:2]))/2e-5==pytest.approx(expected[2][i],abs=1e-7)
        np.testing.assert_allclose((l[2]-r[2])/2e-5,expected[3][:,i],atol=1e-6,rtol=1e-6)
        assert f.delta(v,v+h)==pytest.approx(sum(r[:2])-sum(expected[:2]),abs=1e-12)
    assert abs(expected[3][0,1])>1e-8


def test_missing_wall_kkt_flat_and_singular():
    z,w=prepare([[np.nan,0],[1,np.nan],[np.nan,0]])
    assert w.sum()==3 and list(z.sum(1))==[1,1]
    with pytest.raises(ValueError):
        prepare([[2,0]])
    f=Objective(np.full((3,1),np.nan),4,False)
    v=np.array([1.,0.,0.,1.])
    np.testing.assert_array_equal(f.residual(v,np.array([1.,2.,-3.,4.])),[1,2,0,0])
    np.testing.assert_array_equal(f.residual(v,np.array([1.,2.,3.,-4.])),[1,2,3,-4])
    with pytest.raises(ValueError,match="flat"):
        f.value(np.array([1,0,.5,.5]))
    with pytest.raises(ValueError,match="information"):
        f.diagnostics(np.array([1.,0.,.1,.9]),{})


def test_link_transform_and_scope():
    x,y=(np.array(list(truth(3,i)),float) for i in range(2))
    np.testing.assert_allclose(x[:,0]/1.15,y[:,0])
    np.testing.assert_allclose(x[:,1]*1.15+.25,y[:,1])
    np.testing.assert_array_equal(x[:,2:],y[:,2:])
    with pytest.raises(ValueError):
        list(truth(7,1))


def test_refusals_and_cluster_mcse():
    flags=np.zeros(5000,bool)
    y=np.ones((5000,8),bool)
    y[:250]=False
    p=gate(y,flags)
    assert p['passed'] and p['MCSE']==pytest.approx(np.sqrt(.95*.05/4999))
    flags[-51:]=True
    q=gate(y,flags)
    assert not q['passed'] and q['coverage']==pytest.approx((4750-51)/5000)
    with pytest.raises(ValueError):
        gate(y[1:],flags[1:])
    assert admission(.5,3600)==(3870,False)
    with pytest.raises(ValueError):
        admission(np.nan,3600)


def test_archived_single_use_evidence_and_budget():
    from validation.non_dif_35.report import summarize
    calculated=summarize()
    stored=json.loads((HERE/'summary.json').read_text())
    assert calculated==stored
    assert 0<stored['cpu']<=3600
    assert stored['start_gap_3ML']<=1e-9
    assert not any(p['affordable'] for p in stored['forecast'].values())
    records=stored['cases']
    assert set(stored['forecast'])=={f'C{i}' for i in range(1,8)}
    assert 'B0_4PL_ML_tight' in records
    assert max(records['decimal']['native']['gaps'])<=1e-12
    ml=records['A_3PL_ML_tight']
    assert ml['gaps']['passed'] and abs(ml['native']['LL']+22596.29017964)<=1e-6
    assert not records['A_3PL_MAP_tight']['gaps']['passed']
    for key in ('3PL_MAP_loose','4PL_MAP_loose','4PL_MAP_tight','4PL_ML_loose'):
        failure=records['A_'+key]['native']
        assert not failure['passed'] and 'step limit' in failure['error']
    for name,row in records.items():
        if 'R' in row['resources']:
            assert row['native']['passed']
        if row.get('gaps',{}).get('passed'):
            g=row['gaps']
            assert row['reference']['passed']
            assert row['reference']['mirt']=='1.48'
            assert g['parameters']<=.001 and g['objective']<=.001 and g['LL']<=1e-6
            assert g['KKT']<=1e-5 and g['R_KKT']<=1e-9 and g['probability']<=1e-10
            assert -.001<=g['GH121_R_minus_native']<=.0001
            for ref in ('cov','Oakes_cov'):
                assert g[ref]['SE_ratio']<=1 and g[ref]['scaled']<=.001


def test_pair_inputs_are_siblings_of_job(tmp_path):
    from validation.non_dif_35.link import inputs
    assert inputs(tmp_path/'C3_link'/'pair')==[
        tmp_path/'C3_3PL_ML_X'/'native.json', tmp_path/'C3_3PL_ML_Y'/'native.json']


def test_retained_links_preserve_setup_failure_and_original_inputs():
    from validation.non_dif_35.retained import LOCK
    rec=HERE/'records'
    for path,sha in LOCK.items():
        if path.parent.name.startswith('C3_'):
            file=json.loads((rec/(path.parent.name+'.json')).read_text())[path.name]
            assert file.get('original_before_home_redaction',file['sha256'])==sha
    cases=json.loads((HERE/'summary.json').read_text())['cases']
    assert 'FileNotFoundError' in cases['C3_link']['errors']['link']
    links=cases['C3_retained']['pair/gaps']
    assert set(links)=={'haebara','stocking-lord'}
    assert all(v['passed'] and v['point']<=1e-5 and v['scaled']<=.001
               and v['score']<=1e-5 for v in links.values())
    for name in ('B0_4PL_ML_tight','C6_4PL_MAP_tight','C7_4PL_MAP_tight'):
        assert cases[name]['timeouts']==['native'] and 'reference' not in cases[name]
    assert not cases['C5_3PL_MAP_tight']['reference']['passed']
    for name in ('C1_3PL_ML_tight','C2_3PL_ML_tight','C3_3PL_ML_X','C3_3PL_ML_Y',
                 'C4_3PL_MAP_tight'):
        case=cases[name]
        assert case['counts']['passed'] and case['gaps']['passed']
        assert case['counts']['same_decisions'] and case['integral']['maximum']<=1e-10
