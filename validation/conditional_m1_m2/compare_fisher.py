"""Compatibility gate only. Each SPD test is separate."""
import numpy as np
import json
for row in (45,77,44,76):
    n=48 if row<76 else 60
    P=np.load(f'fisher{row}.npz')
    v=np.fromfile(f'fr{row}.bin','<f8')
    out={'row':row}
    for name,d in [('J',n),('S',n-32)]:
        a=P[name]
        b=v[:2*d*d].reshape(2,d,d).transpose(0,2,1)
        v=v[2*d*d:]
        assert (a[0]<=a[1]).all() and (b[0]<=b[1]).all()
        out[name]=[d*d,float(abs(a.mean(0)-b.mean(0)).max()),float((a[1]-a[0]).max()),float((b[1]-b[0]).max())]
        assert (np.maximum(a[0],b[0])<=np.minimum(a[1],b[1])).all(),out
    assert not len(v)
    print(json.dumps(out))
