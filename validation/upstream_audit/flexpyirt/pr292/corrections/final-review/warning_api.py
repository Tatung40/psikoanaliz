import warnings
import numpy as np
import pandas as pd
from flexpyirt import Model, FourPL, fit
from flexpyirt.errors import ConvergenceWarning
x=pd.DataFrame([[0,0],[1,1]],columns=['i','j'])
m=Model.uniform(FourPL(),items=x.columns)
t=m.parameter_table(x)
for idx,row in t.iterrows():
 if row['item']=='__latent__':value=0. if row['param']=='mean' else 1.
 else:value={'a':3. if row['item']=='i' else 1.,'d':0.,'g':.5-1e-10,'u':.5+1e-10}[row['param']]
 t.loc[idx,'value']=value
 t.loc[idx,'free']=False
r=fit(m,x,table=t,se=None)
with warnings.catch_warnings(record=True) as messages:
 warnings.simplefilter('always')
 got=r.score(pd.DataFrame([[1,0]],columns=x.columns),method='ML')
print(got.to_string())
for w in messages:print(type(w.message).__name__,str(w.message))
assert any(isinstance(w.message,ConvergenceWarning) and 'not certified likelihood suprema' in str(w.message) for w in messages)
assert not np.isfinite(got.theta[0])
