"""Replay retained points and masks, never rerun calibration."""
import json
import hashlib
import pandas as pd
import numpy as np
from .native import OUT,write
from core.polytomous_information import audit,Marginal

if __name__=='__main__':
    results={}
    for i in (2,4):
        d=OUT/str(i)
        n=json.loads((d/'native.json').read_text())
        r=json.loads((d/('ordered' if i==2 else 'correction')/'reference.json').read_text())
        assert n['passed'] and r['passed']
        x=pd.read_csv(d/'x.csv').to_numpy(float).copy(order="C")
        assert hashlib.sha256(x.tobytes()).hexdigest()==n['digest']
        a=audit(Marginal(x,n['model'],4,np.array(n['z']),np.array(n['w'])),
                np.reshape(n['center'],(8,4)),n['ll'])
        results[i]={k:np.max(abs(a[k]-n[k])) for k in ('LL','SE','score','covariance')}
        assert max(results[i].values())<1e-10
    write(OUT/'replay.json',results)
