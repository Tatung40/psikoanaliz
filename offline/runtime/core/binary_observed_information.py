"""Exact observed information for the registered partial binary 1PL_fixed/1PL_common/2PL ML/MAP profiles.

Louis identity: I_obs = sum_r f_r [E(-H_c|x_r) - Cov(S_c|x_r)] - H_prior. It keeps all
cross-item blocks, uses only observed items (missing contributions are zero) and uses
GH61 N(0,1) quadrature. MAP priors are exactly the production priors: 1PL_fixed
b~N(0,2); common/2PL a~LogNormal(0,.5), placed on every item's a (so J copies for
common a, as in mirt1.2 and the R reference). Lognormal Hessian uses the correct
(log a - mu - 1)/(a^2 s^2) + 1/a^2 form (see UPSTREAM_R_DEFECT_REGISTER U1).
"""
import numpy as np
from scipy.special import logsumexp,expit
from scipy.stats import norm,lognorm
def unpack(case,v,J):
 v=np.asarray(v,float)
 if case=="1PL_fixed":return np.ones(J),v
 if case=="1PL_common":return np.repeat(v[0],J),v[1:]
 return v[:J],v[J:]
def index(case,J):
 """Global indices (a_index or -1, b_index) per item."""
 if case=="1PL_fixed":return np.full(J,-1),np.arange(J)
 if case=="1PL_common":return np.zeros(J,int),1+np.arange(J)
 return np.arange(J),J+np.arange(J)
def prepare(x):
 a=np.asarray(x,float)
 if a.ndim!=2 or np.isinf(a).any()or not np.isin(a[np.isfinite(a)],(0,1)).all():raise ValueError("Invalid binary responses")
 patterns,freq=np.unique(np.where(np.isfinite(a),a,-1).astype(int),axis=0,return_counts=True)
 return patterns,freq.astype(float)
def prior(case,estimation,v,J):
 if estimation!="MAP":return 0.,np.zeros(len(v)),np.zeros(len(v))
 v=np.asarray(v,float);g=np.zeros(len(v));h=np.zeros(len(v))
 if case=="1PL_fixed":return float(norm.logpdf(v,0,2).sum()),-v/4,np.full(len(v),-.25)
 s=.5;ia,_=index(case,J);a,_=unpack(case,v,J)
 lp=float(lognorm.logpdf(a,s,scale=1).sum())
 ga=-np.log(a)/(a*s*s)-1/a;ha=(np.log(a)-1)/(a*a*s*s)+1/(a*a)
 np.add.at(g,ia,ga);np.add.at(h,ia,ha)
 return lp,g,h
def evaluate(case,estimation,v,ctx,nodes,w,full=True):
 patterns,freq=ctx;R,J=patterns.shape;p=len(v);a,b=unpack(case,v,J);ia,ib=index(case,J)
 t=nodes[:,None]-b[None,:];eta=a[None,:]*t;P=expit(eta)
 lP=-np.logaddexp(0,-eta);lQ=-np.logaddexp(0,eta)
 obs=patterns>=0;y=np.where(obs,patterns,0).astype(float)
 logs=y@lP.T+(obs&(patterns==0)).astype(float)@lQ.T
 z=logs+np.log(w)[None,:];normal=logsumexp(z,axis=1);W=np.exp(z-normal[:,None])
 ll=float(freq@normal)
 if not full:
  lp,gp,_=prior(case,estimation,v,J);wf=freq[:,None]*W
  Wres=wf.T@y-np.einsum("rq,rj->qj",wf,obs.astype(float))*P          # Q,J: sum_r f W (y-P) on observed
  g=np.zeros(p);np.add.at(g,ib,-a*Wres.sum(0))
  if case!="1PL_fixed":np.add.at(g,ia,(Wres*t).sum(0))
  return ll,lp,g+gp
 # complete score per pattern/node: residual (y-P) on observed items
 resid=(y[:,None,:]-P[None,:,:])*obs[:,None,:]                     # R,Q,J
 Sa=resid*t[None,:,:];Sb=-resid*a[None,None,:]                      # d/da_j, d/db_j
 S=np.zeros((R,len(nodes),p))
 for j in range(J):
  if ia[j]>=0:S[:,:,ia[j]]+=Sa[:,:,j]
  S[:,:,ib[j]]+=Sb[:,:,j]
 m=np.einsum("rq,rqi->ri",W,S)
 lp,gp,hp=prior(case,estimation,v,J)
 g=freq@m+gp
 if not full:return ll,lp,g
 # E(-H_c|x): -H_c = PQ*[t^2, -a t; -a t, a^2] + (y-P)*[0,1;1,0] on observed items
 PQ=P*(1-P);E=np.zeros((p,p));wf=freq[:,None]*W                     # R,Q
 Wobs=np.einsum("rq,rj->qj",wf,obs.astype(float))                   # Q,J weight of observed item j
 Wres=np.einsum("rq,rqj->qj",wf,resid)                              # Q,J
 for j in range(J):
  aa=float(Wobs[:,j]@(PQ[:,j]*t[:,j]**2));bb=float(Wobs[:,j]@(PQ[:,j]))*a[j]**2;ab=-a[j]*float(Wobs[:,j]@(PQ[:,j]*t[:,j]))+float(Wres[:,j].sum())
  if ia[j]>=0:E[ia[j],ia[j]]+=aa;E[ia[j],ib[j]]+=ab;E[ib[j],ia[j]]+=ab
  E[ib[j],ib[j]]+=bb
 second=np.einsum("rq,rqi,rqj->ij",wf,S,S);C=second-np.einsum("r,ri,rj->ij",freq,m,m)
 I=E-C-np.diag(hp)
 return ll,lp,g,(I+I.T)/2,P
def information(case,estimation,v,x,nodes,w):
 ctx=prepare(x);v=np.asarray(v,float);J=ctx[0].shape[1];p=len(v)
 ll,lp,g,I,P=evaluate(case,estimation,v,ctx,nodes,w)
 out=dict(center=v.tolist(),score_per_person=float(np.max(abs(g))/len(x)),common_logLik=ll,common_logPrior=lp,common_objective=ll+lp,probability=P.tolist(),preflight=False)
 ev=np.linalg.eigvalsh(I)
 if ev[0]<=0:return dict(out,error="Observed information is not positive definite")
 mats=[]
 for step in(1e-4,5e-5):
  cols=[]
  for k in range(p):
   h=step*max(1,abs(v[k]));d=np.zeros(p);d[k]=h
   cols.append(-(evaluate(case,estimation,v+d,ctx,nodes,w,False)[2]-evaluate(case,estimation,v-d,ctx,nodes,w,False)[2])/(2*h))
  mats.append(np.column_stack(cols))
 sc=np.sqrt(np.diag(I));den=np.outer(sc,sc)
 stability=float(np.max(abs(mats[0]-mats[1])/den));rich=(4*mats[1]-mats[0])/3;identity=float(np.max(abs(I-rich)/den))
 a,b=unpack(case,v,J);interior=bool(np.max(abs(b))<5.9999 and(case=="1PL_fixed"or np.all((a>.1001)&(a<4.9999))))
 out.update(condition=float(ev[-1]/ev[0]),information_stability=stability,Louis_Richardson_identity=identity,interior=interior,information=I.tolist())
 out["preflight"]=bool(out["score_per_person"]<=1e-5 and out["condition"]<=1e8 and stability<=.001 and identity<=.001 and interior)
 if out["preflight"]:
  Cv=np.linalg.inv(I);out.update(covariance=Cv.tolist(),SE=np.sqrt(np.diag(Cv)).tolist())
 return out
