import ast,json,subprocess,time
from pathlib import Path
import numpy as np
import pandas as pd
from core import multivariate_reml as api,reproducible as rr
from validation.recovery42_reml.readiness import integration_support as support

f,_,_=support.inputs('sparse')
rr.begin('G-Theory')
try:
    raw=rr.public_call('core.multivariate_reml','multivariate',f,*support.ROLE)
finally:rec=rr.finish()
expected=np.array([[39.753855990283334,20.85833211476104],[20.85833211476104,30.000900605675916]])
np.testing.assert_allclose(raw['matrices']['universe'],expected,rtol=1e-8,atol=1e-8)
support.export(raw)
support.replay(rec,raw)
assert raw['status']=='EXPERIMENTAL'

# Execute the actual new screen block on both sides of the method switch.
src=Path('ui/generalizability_advanced_view.py').read_text()
tree=ast.parse(src)
render=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='render')
start=next(i for i,x in enumerate(render.body) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='experimental' for t in x.targets))
block=render.body[start:start+2]
fn=ast.FunctionDef(name='panel',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='data'),ast.arg(arg='selected')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=block,decorator_list=[])
class Fake:
    def __init__(self,enabled):
        self.session_state={};self.enabled=enabled;self.tables=[]
    def checkbox(self,*a,**k):return self.enabled
    def button(self,*a,**k):return True
    def dataframe(self,v):self.tables.append(v)
    def warning(self,v):assert 'GA' in v
    def error(self,v):raise AssertionError(v)
    def caption(self,v):assert 'EXPERIMENTAL' in v
    def subheader(self,v):pass
    def json(self,v):assert 'nll' in v
class Adapter:
    calls=0
    @classmethod
    def multivariate(cls,*a,**k):cls.calls+=1;return raw
for enabled in (False,True):
    st=Fake(enabled)
    exported=[]
    ns=dict(st=st,mv_reml=Adapter,np=np,pd=pd,fingerprint=lambda data,sel:'fixed',displayed=lambda x:None,
            _downloads=lambda tables,settings,prefix:exported.append((tables,settings,prefix)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'panel','exec'),ns)
    ns['panel'](f,dict(zip(('person','facet','dimension','score'),support.ROLE)))
    assert len(st.tables)==(3 if enabled else 0)
    assert len(exported)==int(enabled)
    if enabled:assert exported[0][1]['status']=='EXPERIMENTAL'
assert Adapter.calls==1

from tools.inventory_reproducible import inventory
saved=Path('validation/REPRODUCIBLE_ANALYSIS_INVENTORY.json')
assert json.loads(saved.read_text())==inventory()
catalog=json.loads(Path('ui/locales/messages.json').read_text())
for key in ('mv_reml.0','mv_reml.1','mv_reml.2','mv_reml.3'):
    assert all(catalog[key][loc] for loc in ('tr','en'))
original=subprocess.check_output(['git','show','ca41df9:validation/global_output_closure/MASTER_INVENTORY.csv'])
assert original==Path('validation/global_output_closure/MASTER_INVENTORY.csv').read_bytes()
print('INTEGRATION_PASS numerical parity, method branches, exports, offline replay, tamper rejection, inventory, locale catalog')
