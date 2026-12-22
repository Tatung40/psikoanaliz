"""Physical score and original-point reconciliation; never calls an estimator."""
import ast
from pathlib import Path
import numpy as np
import pytest
from core.joint_dif_physical import *
from tests.joint_receipt_cases import records,point

CASES=records()


@pytest.mark.parametrize('k',list(range(44,108)))
def test_all_64_original_points_reconcile(k):
    f=point(k,CASES);r=CASES[k];n=f.kkt();c=f.kkt(scheme='common');e=r['expected']
    assert f.n_parameters==r['parameters'] and f.feasible()
    assert abs(n['loglik']-r['native_loglik'])<=1e-8
    assert abs(c['loglik']-e.exact_python)<=1e-8
    assert abs(n['kkt_physical_per_person']-e.kkt_native_python)<=1e-10
    assert abs(c['kkt_physical_per_person']-e.kkt_common_python)<=1e-10


@pytest.mark.parametrize('k',[44,76])
@pytest.mark.parametrize('scheme',['native','common'])
def test_independent_feasible_finite_differences(k,scheme):
    f=point(k,CASES,small=True);x=f.x;analytic=f.value_score(x,scheme)[1];numeric=[]
    for i in range(len(x)):
        h=1e-5*max(1.,abs(x[i]));lo,hi=f.bounds[i]
        if x[i]-h<lo:
            a=x.copy();b=x.copy();a[i]+=h;b[i]+=2*h
            v=(-3*f.value_score(x,scheme)[0]+4*f.value_score(a,scheme)[0]-f.value_score(b,scheme)[0])/(2*h)
        elif x[i]+h>hi:
            a=x.copy();b=x.copy();a[i]-=h;b[i]-=2*h
            v=(3*f.value_score(x,scheme)[0]-4*f.value_score(a,scheme)[0]+f.value_score(b,scheme)[0])/(2*h)
        else:
            a=x.copy();b=x.copy();a[i]+=h;b[i]-=h;v=(f.value_score(a,scheme)[0]-f.value_score(b,scheme)[0])/(2*h)
        numeric.append(v)
    assert np.max(np.abs(analytic-numeric))/f.n<=1e-5


def test_physical_kkt_signs_never_logit_gradients():
    x=np.array([0.,1.,.2]);bounds=np.array([[0,.5],[.5,1],[0,.5]])
    r=physical_kkt(x,np.array([-2.,3.,0.]),bounds,20)
    assert r['kkt_physical_per_person']==0
    assert physical_kkt(x,np.array([2.,-3.,0.]),bounds,20)['kkt_physical_per_person']==.15
    with pytest.raises(ValueError):physical_kkt(x,np.zeros(3),bounds,20,scale='logit')
    for bad in (np.nan,np.inf):
        with pytest.raises(ValueError):physical_kkt(x,np.array([bad,0.,0.]),bounds,20)


def test_bound_classification_no_latent_computational_box_or_nudging():
    f=point(76,CASES,small=True);x=f.x.copy()
    for i,k in enumerate(f.keys):
        if k[0]=='c':x[i]=0.
        if k[0]=='u':x[i]=1.
    r=f.boundary_diagnostics(x);assert not r['computational_walls'] and len(r['genuine_faces'])==24
    x[f.keys.index(('c',0,'*',0))]=.5
    assert any(reason=='g=.5' for _,reason in f.boundary_diagnostics(x)['computational_walls'])
    x[f.keys.index(('u',0,'*',0))]=.5;assert not f.feasible(x)
    with pytest.raises(ValueError):f.value_score(x)
    for i,k in enumerate(f.keys):
        if k[0]=='sd':assert np.array_equal(f.bounds[i],[0,np.inf])
    with pytest.raises(ValueError):f.x.setflags(write=True)


def test_no_validation_import_and_scalar_parameters_supported():
    source=Path(__import__('core.joint_dif_physical',fromlist=['x']).__file__).read_text()
    for n in ast.walk(ast.parse(source)):
        if isinstance(n,ast.ImportFrom):assert not (n.module or '').startswith('validation')
        if isinstance(n,ast.Import):assert not any(a.name.startswith('validation') for a in n.names)
    from copy import deepcopy
    c=deepcopy(CASES[44]['coefficients'])
    for q in c.values():
        for item in q['items']:
            for name in item:item[name]=float(np.asarray(item[name]).item())
    f=point(44,CASES,small=True);g=PhysicalLikelihood(f.model,dict(zip(f.scope,f.originals)),c,f.scope,f.names,f.free_slopes,f.free_intercepts,61)
    assert np.array_equal(f.x,g.x)
