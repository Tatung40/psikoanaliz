"""Compare tight R 4PL fit vs experimental Python optimum (matched objective: 61 rect nodes [-6,6], c,d in [0,1]). Aggregates only."""
import sys,json;sys.path.insert(0,'/home/claude/psikoanaliz');exec(open('/tmp/irt/probe4.py').read().split('out={}')[0])
from scipy.optimize import minimize
from core.irt_python_mirt_adapter import fit_python_mirt
T=json.load(open('/tmp/irt/p4/r_tight.json'));pt=np.r_[T['a'],T['b'],T['g'],T['u']]
o=fit_python_mirt(X.astype(int),model='4PL',estimation='ML',n_quadpts=61,tol=1e-4,max_iter=500);m=o.fit.model
pm=np.r_[np.ravel(m.discrimination),np.ravel(m.difficulty),np.ravel(m.guessing),np.ravel(m.upper)]
rq=rule('rect61');lo=np.r_[[1e-3]*J,[-20]*J,[0]*J,[0]*J];hi=np.r_[[20]*J,[20]*J,[1]*J,[1]*J]
po=minimize(lambda p:(lambda t,g:(-t,-g))(*ll(p,rq,True)),pm,jac=True,method='L-BFGS-B',bounds=list(zip(lo,hi)),options=dict(maxiter=20000,ftol=1e-15,gtol=1e-7,maxfun=40000)).x
def pg(p):
    g=ll(p,rq,True)[1];g=np.where((p<=lo+1e-9)&(g<0),0,g);g=np.where((p>=hi-1e-9)&(g>0),0,g);return float(abs(g).max())
def valid(p):
    a,b,c,d=p[:J],p[J:2*J],p[2*J:3*J],p[3*J:];P,_=curves(p,np.linspace(-6,6,1201))
    return dict(c_ge0=bool((c>=0).all()),c_lt_d=bool((c<d).all()),d_le1=bool((d<=1).all()),a_pos=bool((a>0).all()),icc_monotone=bool((np.diff(P,axis=0)>=-1e-12).all()),
                n_c0=int((c<1e-4).sum()),n_d1=int((d>1-1e-4).sum()),min_d_minus_c=float((d-c).min()))
# stability: LL along small perturbation and refit from tight R start
pr2=minimize(lambda p:(lambda t,g:(-t,-g))(*ll(p,rq,True)),np.clip(pt,lo,hi),jac=True,method='L-BFGS-B',bounds=list(zip(lo,hi)),options=dict(maxiter=20000,ftol=1e-15,gtol=1e-7,maxfun=40000)).x
out=dict(R_tight=dict(converged=T['converged'],iterations=T['iterations'],seconds=round(T['seconds'],1),TOL=T['TOL'],quadpts=T['quadpts'],theta_lim=T['theta_lim'],
            LL_R=T['logLik'],LL_matched=float(ll(pt,rq)),pgrad=pg(pt)),
  R_orig=dict(LL_matched=float(ll(pr,rq)),pgrad=pg(pr)),Py_opt=dict(LL_matched=float(ll(po,rq)),pgrad=pg(po)),
  Py_opt_from_Rtight=dict(LL_matched=float(ll(pr2,rq)),pgrad=pg(pr2),vs_Py_opt=cmp(pr2,po)),
  dLL_Rtight_minus_Pyopt=float(ll(pt,rq)-ll(po,rq)),cmp_Pyopt_vs_Rtight=cmp(po,pt),cmp_Pyopt_vs_Rorig=cmp(po,pr),cmp_Rtight_vs_Rorig=cmp(pt,pr),
  valid=dict(Py_opt=valid(po),R_tight=valid(pt)),
  thresholds=dict(ab=.05,cd=.02,dLL=.5,EAP=.02))
c=out['cmp_Pyopt_vs_Rtight'];out['pass']=dict(ab=c['dab']<=.05,cd=c['dcd']<=.02,dLL=abs(out['dLL_Rtight_minus_Pyopt'])<=.5,EAP=c['eap']<=.02)
json.dump(out,open('/tmp/irt/p4/compare_tight.json','w'),indent=1);print(json.dumps(out,indent=1))
