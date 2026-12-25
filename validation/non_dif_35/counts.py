"""Expanded-row check after a single native fit. No alternate estimator."""
import json
from pathlib import Path
import sys

import numpy as np

from .kernel import Objective, prior, prepare
from .native import save
from .patterns import truth


def verify(x,v,k,penalized):
    f=Objective(x,k,penalized)
    ll,lp,g,I,_=f.value(v)
    base,counts=prepare(x[::-1])
    if not (np.array_equal(base,f.z) and np.array_equal(counts,f.f)):
        raise ValueError('order-dependent counts')
    # Reverse original order and sum individual row contributions.
    value,grad,h=prior(v,k,penalized)
    info=-np.diag(h)
    for start in range(0,len(x),2048):
        row=Objective(x[::-1][start:start+2048],k,False,count=False)
        raw,_,s,F,_=row.value(v)
        value+=raw
        grad+=s
        info+=F
    scale=np.sqrt(np.outer(np.diag(I),np.diag(I)))
    V,W=(np.linalg.solve(A,np.eye(len(v))) for A in (info,I))
    se,ref=(np.sqrt(np.diag(A)) for A in (V,W))
    gaps=dict(objective=abs(value-ll-lp),score=max(abs(g-grad)),
              information=np.max(abs(info-I)/scale),
              covariance=np.max(abs(V-W)/np.outer(ref,ref)),SE=max(abs(se-ref)),
              endpoints=np.max(abs((v[:,None]+1.96*se[:,None]*[-1,1])-
                                   (v[:,None]+1.96*ref[:,None]*[-1,1]))))
    if not (gaps['objective']<=1e-6 and gaps['score']<=1e-7
            and max(gaps['covariance'],gaps['information'])<=.001
            and gaps['SE']<=1e-5 and gaps['endpoints']<=1.96e-5
            and max(abs(grad))<=1e-7 and np.linalg.eigvalsh(info)[0]>0
            and np.linalg.cond(info)<=1e8):
        raise ArithmeticError(gaps)
    return gaps,se,ref


def audit(folder):
    p=json.loads((folder/'native.json').read_text())
    idx=int(folder.name[1])
    v=np.array(p['center'])
    k=int(p['model'][0])
    target=np.array(list(truth(idx,int(folder.name.endswith('_Y')))),float).T[:k].ravel()
    gaps,se,ref=verify(np.loadtxt(folder/'data.csv',delimiter=','),v,k,p['estimation']=='MAP')
    gaps['native_EM_distance_SE']=np.max(abs(v-p['em_center'])/ref)
    gaps['same_decisions']=np.array_equal(abs(v-target)<=1.96*se,abs(v-target)<=1.96*ref)
    gaps['passed']=bool(gaps['same_decisions'] and gaps['native_EM_distance_SE']<=.002)
    save(folder/'counts.json',gaps)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
