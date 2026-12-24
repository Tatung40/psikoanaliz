import ast,hashlib,subprocess,types,json,time
from pathlib import Path
import numpy as np
from core import binary_observed_information as B
from validation.targeted_fable import ml4pl as F
count=0
for path in ('core/irt_masked_univariate.py','core/binary_qualified_intervals.py'):
 for node in ast.walk(ast.parse(Path(path).read_text())):
  if not isinstance(node,ast.If) or 'log_likelihood' not in ast.unparse(node.test) or 'common_logLik' not in ast.unparse(node.test):continue
  for a in (np.nan,np.inf,-np.inf,-20.):
   for b in (np.nan,np.inf,-np.inf,-20.,-21.):
    env=dict(np=np,rec=dict(preflight=True,common_logLik=a),z=dict(preflight=True,common_logLik=a),fit=types.SimpleNamespace(log_likelihood=b))
    rejected=eval(compile(ast.Expression(node.test),path,'eval'),env)
    assert rejected==(not np.isfinite(a) or not np.isfinite(b) or abs(a-b)>1e-6)
    count+=1
assert count==60
from core.reproducible import _runtime_assets
assets={str(p)for p in _runtime_assets([dict(module='ui.equating_view',function='ctt_compute')])}
assert any(p.endswith('validation/source_reversal.py')for p in assets)
assert any(p.endswith('validation/SOURCE_REVERSALS.json')for p in assets)
subprocess.run(['Rscript','--vanilla','-e','p<-c(.2,.3,.5);D<-1e12+c(1,2,3);v<-sum(sapply(1:3,function(i)sum(p[i]*p*(D[i]-D)^2)))/20;stopifnot(abs(v-.061)<1e-15);cat("INDEPENDENT_SEE_REFERENCE",v,"\\n")'],check=True)

ns={'np':np}
fn=next(n for n in ast.parse(Path('validation/mega_scientific_closure/see_kernel.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='_variance')
exec(compile(ast.Module(body=[fn],type_ignores=[]),'variance','exec'),ns)
p=np.array([.2,.3,.5]);D=np.array([[1,2,3.],[3,2,1.]])
before=(np.sum((D+1e12)**2*p,axis=1)-((D+1e12)@p)**2)/10
after=ns['_variance'](D+1e12,p,10)
np.testing.assert_allclose(after,[.061,.061],rtol=0,atol=1e-15)
from validation.source_reversal import original_bytes
raw=original_bytes(Path('.'),'validation/mega_scientific_closure/see_kernel.py')
assert raw==subprocess.check_output(['git','show','47266f893df837993367fb38e4491cb24fc709be:validation/mega_scientific_closure/see_kernel.py'])
from core.frequency_qualified_intervals import KERNEL_BLOBS
assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==KERNEL_BLOBS['validation/mega_scientific_closure/see_kernel.py']
x=np.array([[0,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,0],[1,0,1],[1,1,0],[1,1,1]],float)
x[1,1]=np.nan;x[5,2]=np.nan
q,w=np.polynomial.hermite.hermgauss(15);q=q*np.sqrt(2);w=w/np.sqrt(np.pi)
np.savetxt('/tmp/x.csv',x,delimiter=',');np.savetxt('/tmp/quadrature.csv',np.column_stack([q,w]),delimiter=',')
records=[]
for case in ('1PL_fixed','1PL_common','2PL','4PL'):
 for est in (('ML',)if case=='4PL'else('ML','MAP')):
  v=np.array([-.5,0,.5])if case=='1PL_fixed'else np.r_[1.2,[-.5,0,.5]]if case=='1PL_common'else np.r_[[.8,1.2,1.4],[-.5,0,.5]]
  if case=='4PL':v=np.r_[v,[.15,.2,.1],[.85,.9,.8]]
  np.savetxt('/tmp/v.csv',v,delimiter=',')
  subprocess.run(['Rscript','--vanilla','validation/targeted_fable/derivative.R',case,est],check=True)
  out=F.evaluate(v,F.prepare(x),q,w,estimation='ML')if case=='4PL'else B.evaluate(case,est,v,B.prepare(x),q,w)
  H=np.loadtxt('/tmp/H.csv',delimiter=',')
  np.testing.assert_allclose(out[3],H,rtol=1e-5,atol=1e-5)
  records.append(dict(case=case,estimation=est,Hessian_gap=float(abs(out[3]-H).max())))
  if case=='1PL_common'and est=='MAP':assert abs(out[1]-float(np.loadtxt('/tmp/prior.txt')))<1e-12
  if case=='4PL':
   assert out[1]==0 and not F.information(v,x,q,w,estimation='ML')['preflight']
source=Path('core/binary_observed_information.py').read_text()
old='second=np.einsum("rq,rqi,rqj->ij",wf,S,S);C=second-np.einsum("r,ri,rj->ij",freq,m,m)'
new='centered=S-m[:,None,:];T=(np.sqrt(wf)[:,:,None]*centered).reshape(-1,p);C=T.T@T'
assert source.count(old)==1
cand=types.ModuleType('centered_candidate');exec(source.replace(old,new),cand.__dict__)
v=np.r_[[.8,1.2,1.4],[-.5,0,.5]];ctx=B.prepare(x)
a=B.evaluate('2PL','ML',v,ctx,q,w);b=cand.evaluate('2PL','ML',v,ctx,q,w)
np.testing.assert_allclose(a[3],b[3],rtol=1e-12,atol=1e-12)
times=[]
for k in range(5):
 rec={}
 for name,fn in ([('baseline',B.evaluate),('candidate',cand.evaluate)]if k%2 else[('candidate',cand.evaluate),('baseline',B.evaluate)]):
  t=time.process_time()
  for _ in range(100):fn('2PL','ML',v,ctx,q,w)
  rec[name]=time.process_time()-t
 times.append(rec)
# The frozen probe predates #301. Verify both endpoints of that one
# inventory change and require the working file to match #301 byte for byte.
inventory_path = 'validation/global_output_closure/MASTER_INVENTORY.csv'
recovery = '00c02bd8ff02ea381b7e26766573218d484d19e0'
def inventory_bytes(ref):
    return subprocess.check_output(['git', 'show', ref + ':' + inventory_path])
assert inventory_bytes(recovery + '^') == inventory_bytes('47266f893df837993367fb38e4491cb24fc709be')
assert Path(inventory_path).read_bytes() == inventory_bytes(recovery)
assert hashlib.sha256(Path(inventory_path).read_bytes()).hexdigest() == '9d5763532dfd4d8d8d39ce9b48cbe6cc6a71ef0932dc428323198491204bec82'
out=dict(finite_guard_cases=count,SEE_before=before.tolist(),SEE_after=after.tolist(),derivatives=records,centered_Gram_gap=float(abs(a[3]-b[3]).max()),timings=times,new_fits=0,original_promotions=0)
Path('/tmp/evidence.json').write_text(json.dumps(out,indent=2))
print('AUDIT_EVIDENCE',json.dumps(out))

from validation.targeted_fable.replay_amendment import restore
m=json.loads(Path('validation/performance/PRODUCTION_AMENDMENT.json').read_text())
raw=Path('core/reproducible.py').read_bytes()
assert hashlib.sha256(restore(raw)).hexdigest()==m['guarded_sources']['core/reproducible.py']
assert hashlib.sha256(restore(raw+b'\n# mutation\n')).hexdigest()!=m['guarded_sources']['core/reproducible.py']
