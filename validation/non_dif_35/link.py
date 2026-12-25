"""Use the frozen all-anchor 3PL linking estimand unchanged."""
import json
from pathlib import Path
import sys

import numpy as np

from validation.mega_scientific_closure.link_kernel import covariance, gradient
from .native import save


def inputs(folder):
    return [folder.parent.parent/('C3_3PL_ML_'+side)/'native.json' for side in ('X','Y')]


def setup(folder):
    pair=[json.loads(p.read_text()) for p in inputs(folder)]
    cfg=dict(case='3PL',J=8,anchors=[f'M{i:03}' for i in range(1,9)],
             centers=[p['center'] for p in pair],covariances=[p['covariance'] for p in pair],
             full_joint_ML=True,independent_forms=True)
    folder.mkdir()
    save(folder/'INPUT.json',cfg)
    methods={name:covariance(*cfg['centers'],*cfg['covariances'],8,name,three=True)
             for name in ('haebara','stocking-lord')}
    save(folder/'Python.json',methods)


def compare(folder):
    read=lambda key: json.loads((folder/f'{key}.json').read_text())
    r=read("R_RAW")
    if not r["passed"]:
        raise ValueError(r["error"])
    cfg=read("INPUT")
    out={}
    for name,p in read("Python").items():
        q=r['methods'][name]
        V,C=np.array(q['covariance']),np.array(p['covariance'])
        ref,se=np.sqrt(V.diagonal()),np.sqrt(C.diagonal())
        point=max(abs(q[key]-p[key]) for key in ('A','B'))
        scaled=np.max(abs(V-C)/np.outer(ref,ref))
        score=max(abs(gradient([q['B'],q['A']],*cfg['centers'],8,name,False,True)))
        out[name]=dict(point=point,scaled=scaled,SE=max(abs(se-ref)),score=score,
            passed=bool(point<=1e-5 and np.linalg.eigvalsh(V)[0]>0 and scaled<=.001
                        and np.all(abs(se-ref)<=1e-5+.001*ref) and score<=1e-5
                        and p["stability"]<=.001))
    save(folder/'gaps.json',out)


if __name__=='__main__':
    target=Path(sys.argv[1])/'pair'
    (compare if target.exists() else setup)(target)
