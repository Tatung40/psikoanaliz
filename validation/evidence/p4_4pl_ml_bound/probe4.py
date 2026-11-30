"""4PL matched-conditions probe (no production change). GercekVeri scored (707x25), archived R mirt 1.48 4PL ML."""
import json,numpy as np,pandas as pd
from scipy.optimize import minimize
X=pd.read_csv('/tmp/irt/scored_py.csv').to_numpy().astype(float);R=json.load(open('/tmp/irt/r_ref.json'))['4PL'];Py=json.load(open('/tmp/irt/py_params.json'))['4PL']
pr=np.r_[R['a'],R['b'],R['g'],R['u']];pp=np.r_[Py['a'],Py['b'],Py['c'],Py['d']];J=25
def rule(kind):
    if kind=='rect61':q=np.linspace(-6,6,61);w=np.exp(-q*q/2)
    elif kind=='gh61':q,w=np.polynomial.hermite_e.hermegauss(61)
    else:q=np.linspace(-8,8,3201);w=np.exp(-q*q/2)
    return q,w/w.sum()
def ll(p,rq,grad=False):
    q,w=rq;a,b,c,d=p[:J],p[J:2*J],p[2*J:3*J],p[3*J:]
    S=1/(1+np.exp(-a*(q[:,None]-b)));P=np.clip(c+(d-c)*S,1e-12,1-1e-12)
    L=X@np.log(P).T+(1-X)@np.log(1-P).T+np.log(w);m=L.max(1,keepdims=True);E=np.exp(L-m);tot=(np.log(E.sum(1))+m[:,0]).sum()
    if not grad:return tot
    W=E/E.sum(1,keepdims=True);r=W.T@X;n=W.sum(0)[:,None];g=(r-n*P)/(P*(1-P))   # (Q,J)
    da=(g*(d-c)*S*(1-S)*(q[:,None]-b)).sum(0);db=(g*(d-c)*S*(1-S)*(-a)).sum(0);dc=(g*(1-S)).sum(0);dd=(g*S).sum(0)
    return tot,np.r_[da,db,dc,dd]
def curves(p,th=np.linspace(-4,4,161)):
    a,b,c,d=p[:J],p[J:2*J],p[2*J:3*J],p[3*J:];S=1/(1+np.exp(-a*(th[:,None]-b)));P=c+(d-c)*S;I=((d-c)*a*S*(1-S))**2/(P*(1-P));return P,I
def eap(p,rq=None):
    q,w=rule('fine');a,b,c,d=p[:J],p[J:2*J],p[2*J:3*J],p[3*J:];P=np.clip(c+(d-c)/(1+np.exp(-a*(q[:,None]-b))),1e-12,1-1e-12)
    L=X@np.log(P).T+(1-X)@np.log(1-P).T+np.log(w);W=np.exp(L-L.max(1,keepdims=True));W/=W.sum(1,keepdims=True);return W@q
def cmp(p,ref):
    P1,I1=curves(p);P0,I0=curves(ref)
    return dict(dab=float(max(abs(p[:2*J]-ref[:2*J]))),dcd=float(max(abs(p[2*J:]-ref[2*J:]))),icc=float(abs(P1-P0).max()),
        iif_rel=float(abs(I1-I0).max()/I0.max()),tif_rel=float(abs(I1.sum(1)-I0.sum(1)).max()/I0.sum(1).max()),eap=float(abs(eap(p)-eap(ref)).max()))
out={}
rules={k:rule(k) for k in ('rect61','gh61','fine')}
out['LL']={who:{k:float(ll(p,rq)) for k,rq in rules.items()} for who,p in (('R',pr),('Py',pp))}
pyb=[(0.1,5)]*J+[(-6,6)]*J+[(0,.5)]*J+[(.5,1)]*J
viol=[(i//J,i%J,float(v)) for i,(v,(lo,hi)) in enumerate(zip(pr,pyb)) if not lo<=v<=hi]
out['R_viol_python_bounds']=[('abcd'[k],j+1,round(v,4)) for k,j,v in viol]
pr_proj=np.clip(pr,[l for l,_ in pyb],[h for _,h in pyb]);out['R_projected_LL']={k:float(ll(pr_proj,rq)) for k,rq in rules.items()}
# ONE matched experiment: R objective (rect61 [-6,6]), common R-like box (a>0, c,d in [0,1]), start from Python solution, tight tol
rb=[(1e-3,20)]*J+[(-20,20)]*J+[(0,1)]*J+[(0,1)]*J
f=lambda p:tuple(-v for v in ll(p,rules['rect61'],True))
res=minimize(lambda p:(lambda t,g:(-t,-g))(*ll(p,rules['rect61'],True)),pp,jac=True,method='L-BFGS-B',bounds=rb,options=dict(maxiter=20000,ftol=1e-15,gtol=1e-7,maxfun=40000))
po=res.x;out['opt']=dict(success=bool(res.success),nit=int(res.nit),msg=str(res.message),LL={k:float(ll(po,rq)) for k,rq in rules.items()},
   maxgrad=float(abs(ll(po,rules['rect61'],True)[1]).max()),d_below_half=int((po[3*J:]<.5).sum()),boundary=int(((po[2*J:3*J]<1e-4)|(po[3*J:]>1-1e-4)).sum()))
out['grad_at_R']=float(abs(ll(pr,rules['rect61'],True)[1]).max())
out['cmp_Py_vs_R']=cmp(pp,pr);out['cmp_opt_vs_R']=cmp(po,pr)
json.dump(out,open('/tmp/irt/probe4.json','w'),indent=1);print(json.dumps(out,indent=1))
