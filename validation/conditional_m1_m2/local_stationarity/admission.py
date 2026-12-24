"""Read-only admission check at the frozen points. No optimizer import or call."""
from pathlib import Path
import json, hashlib, numpy as np
root=Path('paired_q/screen')
ledger=(root/'attempts.jsonl').read_bytes()
assert hashlib.sha256(ledger).hexdigest()=='0177592e0b7dd33c168e9caaad4502f78aea336266598daa8cef631320268d20'
rows=list(map(json.loads,ledger.splitlines()))
seen=set()
for a in rows:
    if a['event']!='candidate' or a['id'][0]!='4':continue
    key=a['id']+a['role']
    assert key not in seen
    seen.add(key)
    free={6} if a['role']=='H0' else {2,6}
    walls=set()
    for j,group in enumerate(('reference','F1','F2')):
        q=a['details']['coefficients'][group]
        X=np.array([[e[k][0] for k in ('discrimination','difficulty','guessing','upper')] for e in q['items']])
        retained=np.fromfile(Path(__file__).parent/(key+str(j)+'.bin'),'<f8')
        assert retained.size==4850 and np.array_equal(retained[:50],np.r_[X.flatten(),q['mean'],q['var']])
        if not j:ref=X
        assert q['var']>2e-6
        for i,x in enumerate(X):
            for k,(u,l,h) in enumerate(zip(x,(.1,-6,0,.5),(5,6,.5,1))):
                assert l<=u<=h
                local=i in free and k<2
                if not local:assert u==ref[i,k]
                if (k!=2 and u-l<=1e-6) or (k!=3 and h-u<=1e-6):
                    assert u in (l,h)
                    walls.add(f"{j if local else 0}/M{i+1}/{'abgu'[k]}={u:g}")
    if not walls:raise RuntimeError('Unanticipated wall-free point')
    print(key,'STOP_WALL',*sorted(walls))
assert seen=={f'4-{i}H{j}' for i in (1,2,3) for j in (0,1)}
