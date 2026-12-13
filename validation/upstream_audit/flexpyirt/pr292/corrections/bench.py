import time, pandas as pd, numpy as np
from test_m4_scoring import _fixed_3pl
r=_fixed_3pl([3.,1.],[-6.,-2.],[.2,.2])
y=pd.DataFrame([[1,0],[1,np.nan],[np.nan,0],[np.nan,np.nan]],columns=['c1','c2'])
r.score(y,method='ML')
t=time.perf_counter(); got=r.score(y,method='ML'); elapsed=time.perf_counter()-t
print('warm seconds',elapsed,'four patterns',got.theta.tolist())
