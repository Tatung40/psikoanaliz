import numpy as np, theta as T
from types import SimpleNamespace
from theta.models import get_spec
from theta.api import IRTModel
a,b,c,d=np.array([[4,4,.7],[-1.5,2,0],[.1,.1,.1],[1,1,1]])
def L(t):
 p=c+(d-c)/(1+np.exp(-a*(t-b)))
 return p[0]*p[1]*(1-p[2])
t,se=T.score([[1,1,0]],a,b,c,d,method="ML")
print('ML, SE, L, L(2.5), tails',t,se,L(t[0]),L(2.5),.009,0)
for s in [1.,10000.]:
 print('scale',s,T.score([[1,0,np.nan],[np.nan]*3],np.ones(3)/s,np.zeros(3),np.zeros(3),d,method='ML',prior_sd=s))
r=SimpleNamespace(a=np.ones(3),b=np.zeros(3),c=np.zeros(3),d=d,nodes=np.array([40.,60.]),weights=np.array([.5,.5]),spec=get_spec("2PL"))
m=IRTModel(r)
for method in ['EAP','MAP']:
 for kw in [{},dict(prior_mean=2.,prior_sd=3.)]:
  print(method,kw,m.score([[np.nan]*3],method=method,**kw))
try: print(m.standard_errors([[np.nan]*3]))
except np.linalg.LinAlgError as e: print(type(e),e)
from unittest.mock import patch
H=np.eye(6)
H[:2,:2]=[[-1,2],[2,-1]]
with patch('theta.info.jax.hessian',return_value=lambda *args:H):
 print('injected indefinite',np.linalg.eigvalsh(H),m.standard_errors([[1,1,0]])['a'])
