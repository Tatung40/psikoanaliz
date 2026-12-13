import time, numpy as np, pandas as pd
from test_m4_scoring import _fixed_3pl
from flexpyirt._ml_adaptive import search
start=time.perf_counter()
for scale,center in [(1.,2.),(1000.,2.015625)]:
 a=np.array([3.,1.])*scale; d=-a*center
 expected=center+(2.346364765199-2)/scale
 r=_fixed_3pl(a.tolist(),d.tolist(),[.2,.2])
 t0=time.perf_counter(); got=r.score(pd.DataFrame([[1,0],[1,np.nan],[np.nan,0],[np.nan,np.nan]],columns=['c1','c2']),method='ML')
 elapsed=time.perf_counter()-t0
 print('scale',scale,'score seconds',elapsed,got.to_string(),flush=True)
 np.testing.assert_allclose(got.iloc[0],[expected,.837843232775/scale],rtol=1e-5,atol=1e-7)
 assert np.isposinf(got.theta[1]) and np.isneginf(got.theta[2]) and np.isnan(got.iloc[3]).all()
 print('bound search',search(a,d,np.array([.2,.2]),np.ones(2),np.array([1,0])),flush=True)
# Genuine infinite mixed response (exact monotonicity theorem).
got=search(np.array([1.7,1.7]),np.array([1.7,-1.7]),np.array([.25,.25]),np.ones(2),np.array([0,1]))
assert np.isneginf(got[0]) and got[2]
print('mixed plateau',got,flush=True)
# Budget exhaustion must be explicit.
got=search(np.array([3.,1.]),np.array([-6.,-2.]),np.array([.2,.2]),np.ones(2),np.array([1,0]),budget=1)
assert not got[2] and np.isnan(got[0]); print('budget unresolved',got,flush=True)
print('total seconds',time.perf_counter()-start,flush=True)
constant=search(np.zeros(2),np.zeros(2),np.array([.2,.2]),np.ones(2),np.array([1,0]))
assert not constant[2] and np.isnan(constant[0]); print('constant likelihood unresolved',constant)
