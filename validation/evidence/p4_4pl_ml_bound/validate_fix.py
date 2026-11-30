"""Production 4PL ML (refined) vs tight R mirt 1.48 reference (non-converged, disclosed). Aggregates only."""
import sys,json;sys.path.insert(0,'/home/claude/psikoanaliz');exec(open('/tmp/irt/probe4.py').read().split('out={}')[0])
from core.irt_python_mirt_adapter import fit_python_mirt
T=json.load(open('/tmp/irt/p4/r_tight.json'));pt=np.r_[T['a'],T['b'],T['g'],T['u']]
o=fit_python_mirt(X.astype(int),model='4PL',estimation='ML',n_quadpts=61,tol=1e-4,max_iter=500);m=o.fit.model
p=np.concatenate([np.ravel(m.parameters[k]) for k in ('discrimination','difficulty','guessing','upper')])
c=cmp(p,pt);rq=rule('rect61');a,b,cc,d=p[:J],p[J:2*J],p[2*J:3*J],p[3*J:];P,_=curves(p,np.linspace(-6,6,1201))
out=dict(refinement=o.refinement,LL_py=o.fit.log_likelihood,dLL_matched_rect61=float(ll(p,rq)-T['logLik']),cmp_vs_Rtight=c,
 valid=dict(a_pos=bool((a>0).all()),c_lt_d=bool((cc<d).all()),c_ge0=bool((cc>=0).all()),d_le1=bool((d<=1).all()),monotone=bool((np.diff(P,axis=0)>=-1e-12).all())),
 R_reference=dict(converged=T['converged'],iterations=T['iterations'],TOL=T['TOL']))
out['pass']=dict(ab=c['dab']<=.05,cd=c['dcd']<=.02,dLL=abs(out['dLL_matched_rect61'])<=.5,EAP=c['eap']<=.02)
json.dump(out,open('/tmp/irt/p4/validate_fix.json','w'),indent=1);print(json.dumps(out))
