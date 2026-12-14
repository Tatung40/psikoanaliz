import json, math, statistics as S
from pathlib import Path
rows={}
for path in Path('/tmp/pcm-archive').rglob('worker*.jsonl'):
 for line in path.open():
  r=json.loads(line);k=r['replicate']
  assert k not in rows
  rows[k]=[S.mean(r['profiles'][p]['covered']) for p in ('partial','complete')]
assert set(rows)==set(range(5000))
y,c=zip(*(rows[k]for k in range(5000)))
my,mc=S.mean(y),S.mean(c)
vy,vc=S.variance(y),S.variance(c)
cov=S.covariance(y,c)
assert abs(my-.94985)<1e-12 and abs(mc-.95005)<1e-12
assert abs(math.sqrt(vy/5000)-.0006652072359799063)<1e-12
assert abs(math.sqrt(vc/5000)-.0006594213124349704)<1e-12
residual=vy+vc-2*cov
out=dict(artifact_id=16086271185,clusters=5000,means=[my,mc],variances=[vy,vc],covariance=cov,
 rho=cov/math.sqrt(vy*vc),fixed_beta=1,coefficient_estimated=False,
 known_control_mean_variance_fraction=residual/vy,
 estimated_control_mean_variance_fraction={str(R):(residual/R+vc/5000)/(vy/R)for R in (1000,5000)},
 caveat='Prospective only. An archived complete-data coverage mean may be used with independent future pairs under exactly the same DGP. Beta=1 fixed. Do not treat .95005 as the true mean or reuse these outcomes as new confirmation.')
Path('/tmp/control.json').write_text(json.dumps(out,indent=2))
print('CONTROL_EVIDENCE',json.dumps(out))
