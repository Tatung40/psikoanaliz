"""Compare actual independent link functions, including the full 2 by 2 covariance."""
import json
import numpy as np
from pathlib import Path
from validation.mega_scientific_closure.link_kernel import covariance, gradient

def read(tag,field):
    return np.loadtxt(tag+"."+field,delimiter=",")
tags=("x2ML","y2ML")
a,b=[read(tag,"par")[:,:2].T.ravel() for tag in tags]
for method in ("Haebara","Stocking-Lord"):
    r=json.loads(Path(method+".link").read_text())
    assert r["code"]==0
    actual=covariance(a,b,*[read(tag,"cov") for tag in tags],9,method.lower())
    V=np.array(r["V"])
    point=np.array([r["B"],r["A"]])
    def grad(v):
        return gradient(v,a,b,9,method.lower(),False,False)
    def eigen(v):
        H=np.column_stack([(grad(v+h)-grad(v-h))/2e-5 for h in 1e-5*np.eye(2)])
        return np.linalg.eigvalsh((H+H.T)/2)[0]
    v=np.array([actual["B"],actual["A"]])
    sd=np.sqrt(V.diagonal())
    gap=max(abs(v-point))
    relative=max(abs(np.sqrt(actual["covariance"].diagonal())/sd-1))
    standard=np.max(abs(V-actual["covariance"])/np.outer(sd,sd))
    print(method,gap,relative,standard,max(abs(grad(point))),eigen(v),eigen(point))
    assert min(eigen(v),eigen(point))>0 and max(abs(grad(point)))<=1e-5
    assert gap<=1e-7 and relative<=1e-5 and standard<=1e-5
