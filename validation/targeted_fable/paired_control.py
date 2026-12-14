import json
from pathlib import Path
import numpy as np
rows={}
for path in Path('/tmp/pcm-archive').rglob('worker*.jsonl'):
 for line in path.open():
  r=json.loads(line);k=r['replicate']
  assert k not in rows
  rows[k]=[np.mean(r['profiles'][p]['covered']) for p in ('partial','complete')]
assert set(rows)==set(range(5000))
z=np.array([rows[k]for k in range(5000)])
means=z.mean(0);cov=np.cov(z.T,ddof=1);se=np.sqrt(np.diag(cov)/5000)
np.testing.assert_allclose(means,[.94985,.95005],rtol=0,atol=1e-12)
np.testing.assert_allclose(se,[.0006652072359799063,.0006594213124349704],rtol=1e-10,atol=1e-12)
rho=cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])
var=cov[0,0]+cov[1,1]-2*cov[0,1]
out=dict(artifact_id=16086271185,paired_clusters=5000,means=means.tolist(),covariance=cov.tolist(),correlation=float(rho),
 beta=1,beta_estimated=False,known_mean_fraction=float(var/cov[0,0]),
 prospective_fraction={str(R):float((var/R+cov[1,1]/5000)/(cov[0,0]/R))for R in [1000,5000]},
 caveat='Prospective only. The archive control mean is independent of future confirmation, not these paired outcomes. Fixed beta=1. No altered gates or certification.')
Path('/tmp/control.json').write_text(json.dumps(out,indent=2))
print('CONTROL_EVIDENCE',json.dumps(out))
