"""Parity decisions; no status writes."""
import json
from pathlib import Path
import numpy as np
from .kernel import Objective, grid
from .native import save


def comparison(p,r):
    v=np.array(p['center'])
    w=np.array(r['R_point'])
    k=int(p['model'][0])
    j=p['J']
    z=grid()[0]
    a,b,c,*upper=v.reshape(k,-1)
    from scipy.special import expit
    prob=c+((upper[0] if upper else 1)-c)*expit((z[:,None]-b)*a)
    result=dict(parameters=max(abs(v-w)),objective=abs(r['R_objective']-p['LL']-p['prior']),
                probability=np.max(abs(prob-np.array(r['P']))),
                LL=abs(p['LL']-r['mirt_LL']),KKT=p['KKT'],R_KKT=r['R_KKT'])
    se=np.array(p['SE'])
    for key in ('cov','Oakes_cov'):
        if key not in r:
            continue
        V=np.array(r[key])
        ref=np.sqrt(np.diag(V))
        result[key]=dict(max_SE=max(abs(ref-se)),
                         SE_ratio=max(abs(ref-se)/(1e-5+.001*ref)),
                         scaled=np.max(abs(V-np.array(p['covariance']))/np.outer(ref,ref)))
    return result


def check(folder):
    p=json.loads((folder/'native.json').read_text())
    r=json.loads((folder/'reference.json').read_text())
    if not p['passed'] or 'P' not in r or 'cov' not in r:
        raise ValueError("no comparable converged pair")
    result=comparison(p,r)
    x=np.genfromtxt(folder/'data.csv',delimiter=',')
    k=int(p['model'][0])
    f=Objective(x,k,p['estimation']=='MAP',order=121)
    def high(v):
        ll,lp,*_=f.value(np.array(v))
        return ll+lp
    result['GH121_R_minus_native']=high(r['R_point'])-high(p['center'])
    result['passed']=bool(r['passed'] and result['parameters']<=.001
        and result['objective']<=.001 and result['probability']<=1e-10 and result['LL']<=1e-6
        and -.001<=result['GH121_R_minus_native']<=.0001
        and all(result[key]['scaled']<=.001 and result[key]['SE_ratio']<=1 for key in ('cov','Oakes_cov')))
    return result


if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1])
    result=check(folder)
    save(folder/'gaps.json',result)
    print(result)
