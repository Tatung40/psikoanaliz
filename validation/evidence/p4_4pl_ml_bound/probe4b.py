import sys;sys.path.insert(0,'/home/claude/psikoanaliz');exec(open('/tmp/irt/probe4.py').read().split('out={}')[0])
from core.irt_python_mirt_adapter import fit_python_mirt
o=fit_python_mirt(X.astype(int),model='4PL',estimation='ML',n_quadpts=61,tol=1e-4,max_iter=500)
m=o.fit.model;pm=np.r_[np.ravel(m.discrimination),np.ravel(m.difficulty),np.ravel(m.guessing),np.ravel(m.upper)]
rules={k:rule(k) for k in ('rect61','gh61','fine')}
po=None
res=minimize(lambda p:(lambda t,g:(-t,-g))(*ll(p,rules['rect61'],True)),pm,jac=True,method='L-BFGS-B',bounds=[(1e-3,20)]*J+[(-20,20)]*J+[(0,1)]*(2*J),options=dict(maxiter=20000,ftol=1e-15,gtol=1e-7,maxfun=40000))
def pg(p,lo,hi):
    g=ll(p,rules['rect61'],True)[1];g=np.where((p<=lo+1e-9)&(g<0),0,g);g=np.where((p>=hi-1e-9)&(g>0),0,g);return float(abs(g).max())
lo=np.r_[[1e-3]*J,[-20]*J,[0]*J,[0]*J];hi=np.r_[[20]*J,[20]*J,[1]*J,[1]*J]
print(dict(pyML_conv=bool(o.fit.converged),pyML_LL={k:round(float(ll(pm,rq)),3) for k,rq in rules.items()},pyML_d_min=float(pm[3*J:].min()),
  pyML_at_bound_d05=int((pm[3*J:]<=0.5+1e-6).sum()),pyML_pgrad=pg(pm,lo,hi),R_pgrad=pg(pr,lo,hi),
  opt_LL={k:round(float(ll(res.x,rq)),3) for k,rq in rules.items()},opt_pgrad=pg(res.x,lo,hi),
  cmp_pyML_vs_R=cmp(pm,pr),cmp_optML_vs_R=cmp(res.x,pr),cmp_optML_vs_pyML=cmp(res.x,pm)))
