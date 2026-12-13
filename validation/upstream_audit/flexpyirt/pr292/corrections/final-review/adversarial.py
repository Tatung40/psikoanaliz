"""Deterministic probes of patch-specific defects and interval bounds."""
import decimal, importlib.util, pathlib, sys
import numpy as np
from flexpyirt import _ml_adaptive as corrected

spec=importlib.util.spec_from_file_location('old_ml',pathlib.Path(__file__).with_name('before-ml.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
a=np.array([3.,1.]);d=np.zeros(2);y=np.array([1,0])
g=np.full(2,.5-1e-10);u=np.full(2,.5+1e-10)
for module in [old,corrected]:
 result=module.search(a,d,g,u,y)
 print(module.__name__,'near-flat',result)
 if module is corrected:assert not result[2] and np.isnan(result[0])
 else: assert np.isneginf(result[0])
# Independent high-precision likelihood witnesses against every visited interval bound.
decimal.getcontext().prec=80
D=decimal.Decimal

def ll(t,a,d,g,u,y):
 total=D(0)
 for aa,dd,gg,uu,yy in zip(a,d,g,u,y,strict=True):
  z=D(float(aa))*D(float(t))+D(float(dd))
  q=1/(1+(-z).exp())
  p=D(float(gg))+(D(float(uu))-D(float(gg)))*q
  total+=(p if yy else 1-p).ln()
 return float(total)

for module in [old,corrected]:
 # Subnormal asymptotes expose the old unscaled derivative denominator floor.
 aa=np.array([1.,1.]);dd=np.array([0.,-3.]);gg=np.array([1e-320,.2]);uu=np.array([2e-320,1.])
 intervals=[]
 def trace(frame,event,value):
  if event=='return' and frame.f_code.co_name=='upper':
   loc=frame.f_locals
   intervals.append((loc.get('lower',loc.get('l')),loc['r'],float(value)))
 sys.setprofile(trace)
 result=module.search(aa,dd,gg,uu,y)
 sys.setprofile(None)
 violations=[]
 for low,high,bound in intervals:
  for t in np.linspace(low,high,7):
   exact=ll(t,aa,dd,gg,uu,y)
   if exact>bound+1e-10:violations.append((low,high,exact-bound))
 print(module.__name__,'subnormal intervals',len(intervals),'violations',violations[:3], 'result',result)
 if module is corrected: assert not violations
 else: assert violations
# Category complementation preserves likelihood and the recovered mode, including negative slopes.
for polarity in [1,-1]:
 aa=np.array([3.,1.])*polarity; dd=np.array([-6.,-2.])*polarity
 gg=np.array([.2,.2]) if polarity==1 else np.zeros(2)
 uu=np.ones(2) if polarity==1 else np.array([.8,.8])
 yy=y if polarity==1 else 1-y
 result=corrected.search(aa,dd,gg,uu,yy)
 print('complement',polarity,result)
 assert result[2];np.testing.assert_allclose(result[:2],[2.346364765199,.837843232775],atol=1e-7)

# A product underflow must not erase the sign of a monotone item.
for module in [old,corrected]:
 result=module.search(np.array([1e-200,1.]),np.zeros(2),np.array([1e-200,.2]),np.array([2e-200,.3]),y)
 print(module.__name__,'slope-sign underflow',result,'left limit 8e-201 right limit 1.4e-200')
 if module is corrected: assert result[2] and np.isposinf(result[0])
 else: assert np.isneginf(result[0])

# Independent proof for the underflow probe: for t<=0, P1<=1.5e-200 and P0<=.8,
# giving <=1.2e-200<1.4e-200. For t>=0, q2=sigmoid(-t)<=q1=sigmoid(-1e-200*t),
# so excess above the right limit is 1e-200*(.2*q2-q1*(.7+.1*q2))<0.

# Avoid reconstructing the upper category asymptote through cancellation.
for module in [old,corrected]:
 captured=[]
 def capture_terms(frame,event,value):
  if event=='return' and frame.f_code.co_name=='terms' and frame.f_locals['t']==np.inf:
   captured.append(float(value[0]))
 sys.setprofile(capture_terms)
 module.search(np.array([3.,1.]),np.array([-6.,-2.]),np.array([.3,.2]),np.array([np.nextafter(1.,0.),1.]),np.array([0,1]))
 sys.setprofile(None)
 expected=np.log1p(-np.nextafter(1.,0.))
 print(module.__name__,'near-unit upper category log asymptote',captured[0],'expected',expected)
 if module is corrected: np.testing.assert_allclose(captured[0],expected,atol=1e-14)
 else: assert np.isneginf(captured[0])
