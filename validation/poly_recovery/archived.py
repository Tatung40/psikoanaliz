"""No item fits. Replay saved GRM/GPCM links and the joint RSM free information."""
import io,json
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from core.irt_rsm import _nodes,rsm_steps,category_log_probs
from core.polytomous_information import rsm_information
from core.polytomous_link_newton import solve
from .native import OUT,ROOT,write


def gaps(C,V):
    a,b=np.sqrt(np.diag(C)),np.sqrt(np.diag(V))
    return dict(SE=max(abs(a-b)),ratio=max(abs(a-b)/(1e-5+.001*b)),
                covariance=np.max(abs(C-V)/np.outer(b,b)))


def links(family):
    d=json.loads((ROOT.parent/f'global_output_closure/MASTER_SECOND_{family}_LINK_EVIDENCE.json').read_text())
    X,Y=[d['forms'][side]['packet'] for side in ('X','Y')]
    V=block_diag(X['covariance'],Y['covariance'])
    center=np.r_[X['center'],Y['center']]
    t,w=np.polynomial.hermite.hermgauss(30)
    result={}
    for m in ('HB','SL'):
        r=d['R_methods'][m]
        p=solve(center,V,family,m,t*np.sqrt(2),w/np.sqrt(np.pi))
        a=gaps(np.array(p['covariance']),np.array(r['covariance']))
        delta=max(abs(np.array(p['AB'])-r['AB']))
        result[m]=dict(**a,AB=delta,gradient=p['gradient_max'],passed=bool(
            p['passed'] and r['passed'] and all(r['gates'].values()) and delta<=1e-5
            and a['ratio']<=1 and a['covariance']<=.001))
    return result


def rsm():
    f=json.loads((ROOT.parent/'rsm_se/EVIDENCE.json').read_text())
    def get(key):
        return pd.read_csv(io.StringIO(f['files'][key])).to_numpy(float)
    p=json.loads(f['files']['point.json'])
    x=get('data.csv')
    j=x.shape[1]
    steps=rsm_steps(p['delta'],p['tau'])
    t,lw=_nodes(61)
    logp=category_log_probs(t*p['sigma'],steps)
    ll=np.logaddexp.reduce(sum(logp[:,i,x[:,i].astype(int)].T for i in range(j))+lw,axis=1).sum()
    from core.irt_rsm import _Spec
    bounds=np.array(_Spec("RSM",j,4,"rasch").bounds())
    v=np.r_[p["delta"],p["tau"][:-1],np.log(p["sigma"])]
    wall=np.any(np.minimum(v-bounds[:,0],bounds[:,1]-v)<=1e-6)
    rec=rsm_information(dict(model='RSM',identification='rasch',converged=f['report']['checks']['cached_score'],at_bound=wall,
        points=61,k=j,C=4,x=x,obs=np.isfinite(x),sd=p['sigma'],steps=steps,loglik=ll))
    T=np.insert(np.eye(j+3),j+2,0,axis=0)
    T[j+2,j:j+2]=-1
    T[-1,-1]=p['sigma']
    a=gaps(T@rec['covariance']@T.T,get('R_covariance.csv'))
    return dict(**a,KKT=rec['score'],condition=rec['condition'],passed=bool(
        rec['score']<=1e-6 and a['ratio']<=1 and a['covariance']<=.001))


if __name__=='__main__':
    for name in ('GRM','GPCM','RSM'):
        try:
            record=rsm() if name=='RSM' else links(name)
        except Exception as exc:
            record=dict(error=repr(exc))
        write(OUT/(name+'.json'),record)
