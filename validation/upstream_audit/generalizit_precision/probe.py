import contextlib, io, json, math, sys, traceback
import numpy as np
import pandas as pd
from generalizit import GeneralizIT
from generalizit.g_theory_utils import adjust_for_fixed_effects
from importlib.metadata import version

def oracle(x):
    x=np.array(x,dtype=float)
    n,k=x.shape
    z=x-x.mean()
    a=z.mean(axis=1,keepdims=True)
    b=z.mean(axis=0,keepdims=True)
    e=z-a-b
    mse=(e**2).sum()/((n-1)*(k-1))
    return np.array([(k*(a**2).sum()/(n-1)-mse)/k,
                     (n*(b**2).sum()/(k-1)-mse)/n,mse])
def coeff(v,k):
    p,i,e=np.maximum(v,0)
    return [p/(p+(i+e)/k),p/(p+e/k)]
def probe(x,scale,shift):
    y=np.array(x)*scale+shift
    n,k=y.shape
    data=pd.DataFrame(dict(p=np.repeat(range(n),k),i=np.tile(range(k),n),score=y.ravel()))
    v=oracle(x)*scale**2
    report=dict(scale=scale,shift=shift,expected_v=v.tolist(),expected_g=coeff(v,k))
    gt=GeneralizIT(data,design_str='p x i',response='score')
    gt.calculate_anova()
    report['T']={str(a):float(b) for a,b in gt.design.T.items()}
    report['actual_v']=gt.design.anova_table.loc[['p','i','p x i'],'Variance'].tolist()
    report['v_ok']=bool(np.allclose(report['actual_v'],v,rtol=2e-6,atol=scale**2*1e-7))
    try:
        gt.calculate_g_coefficients()
        report['actual_g']=gt.design.g_coeffs_table.loc['p',['phi^2','rho^2']].tolist()
        report['g_ok']=bool(np.allclose(report['actual_g'],coeff(v,k),rtol=0,atol=5.00001e-5))
    except Exception as e:
        report['g_error']=repr(e)
        report['g_ok']=False
    try:
        gt.calculate_d_study(d_study_design={'p':[n],'i':[k,2*k]})
        report['D']={a:b.loc['p',['phi^2','rho^2']].tolist() for a,b in gt.design.d_study_dict.items()}
        report['d_ok']=len(report['D'])==2 and all(np.allclose(a,coeff(v,l),rtol=0,atol=5.00001e-5) for a,l in zip(report['D'].values(),[k,2*k]))
    except Exception as e:
        report['d_error']=repr(e)
        report['d_ok']=False
    return report
def fixed(scale):
    # Direct helper contract, not certification of full fixed-facet design.
    v={'p':('p',),'i':('i',),'r':('r',),'p x i':('p','i')}
    d=pd.DataFrame({'Variance':np.array([3.,1.,2.,.25])*scale**2},index=v)
    levels=pd.DataFrame(.5,index=v,columns=v)
    _,a=adjust_for_fixed_effects(v,d,levels,['i'])
    actual=float(a.at['p','Variance'])
    return dict(scale=scale,actual=actual,expected=3.125*scale**2,ok=bool(np.isclose(actual,3.125*scale**2,rtol=1e-12,atol=0)))
mode=sys.argv[1]
reports=[]
with contextlib.redirect_stdout(io.StringIO()):
    for x in ([[0,1],[2,4]],[[0,2],[2,0]]):
        for s,b in [(1.,0.),(.1,0.),(.01,0.),(.001,0.),(10.,0.),(1.,7.),(.01,.1)]:
            try: reports.append(probe(x,s,b))
            except Exception as e: reports.append(dict(scale=s,shift=b,error=repr(e),v_ok=False,g_ok=False,d_ok=False))
    fixes=[fixed(s) for s in [1.,.001]]
print(json.dumps(dict(mode=mode,version=version('generalizit'),reports=reports,fixed=fixes),indent=2,allow_nan=True))
if mode=='patched':
    assert all(a['v_ok'] for a in reports),reports
    # Negative-components fixture has zero person universe after clipping,
    # but positive interaction; its coefficients are well-defined at zero.
    assert all(a['g_ok'] and a['d_ok'] for a in reports),reports
    assert all(a['ok'] for a in fixes),fixes
else:
    assert reports[0]['g_ok'],reports[0]
    assert not reports[3]['v_ok'],reports[3]
    assert not fixes[1]['ok'],fixes
