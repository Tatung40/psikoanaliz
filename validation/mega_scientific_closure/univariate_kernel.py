"""Physical-coordinate observed ML/MAP likelihood. No estimator change, no imputation."""
import copy
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm,lognorm,beta
from validation.global_output_batch5.joint_kernel import hessian
def vector(cfg,parameters):
 J=cfg["J"];case=cfg["case"]
 if case in("1PL_fixed","1PL_common","2PL","3PL"):
  a=np.asarray(parameters.get("discrimination",np.ones(J)));b=np.asarray(parameters["difficulty"]);c=np.asarray(parameters.get("guessing",np.zeros(J)))
  return b.copy()if cfg["fixed"]else np.r_[a[0],b]if cfg["common"]else np.r_[a,b,c]if case=="3PL"else np.r_[a,b]
 if case=="NRM":return np.column_stack((np.asarray(parameters["slopes"])[:,1:],np.asarray(parameters["intercepts"])[:,1:])).ravel()
 a=np.asarray(parameters["discrimination"]);b=np.asarray(parameters["thresholds"if case=="GRM"else"steps"])
 return b.ravel()if case=="PCM"else np.column_stack((a,b)).ravel()
def blocks(cfg,v):
 J=cfg["J"];C=cfg["n_categories"];case=cfg["case"];v=np.asarray(v,float)
 if case in("1PL_fixed","1PL_common","2PL","3PL"):
  if cfg["fixed"]:a=np.ones(J);b=v;c=np.zeros(J)
  elif cfg["common"]:a=np.repeat(v[0],J);b=v[1:];c=np.zeros(J)
  else:a=v[:J];b=v[J:2*J];c=v[2*J:]if case=="3PL"else np.zeros(J)
  return dict(a=a,b=b,c=c)
 if case=="NRM":
  z=v.reshape(J,2*(C-1));return dict(a=np.column_stack((np.zeros(J),z[:,:C-1])),b=np.column_stack((np.zeros(J),z[:,C-1:])))
 if case=="PCM":return dict(a=np.ones(J),b=v.reshape(J,C-1))
 z=v.reshape(J,C);return dict(a=z[:,0],b=z[:,1:])
def apply(cfg,model,v):
 b=blocks(cfg,v);case=cfg["case"]
 if case in("1PL_fixed","1PL_common","2PL","3PL"):
  p=dict(difficulty=b["b"])
  if not cfg["fixed"]:p["discrimination"]=b["a"]
  if case=="3PL":p["guessing"]=b["c"]
  model.set_parameters(**p)
 elif case=="NRM":model.set_parameters(slopes=b["a"],intercepts=b["b"])
 elif case=="PCM":model.set_parameters(steps=b["b"])
 else:model.set_parameters(discrimination=b["a"],**{"thresholds"if case=="GRM"else"steps":b["b"]})
def prior(cfg,v):
 if cfg["estimation"]!="MAP":return 0.
 p=blocks(cfg,v)
 if cfg["fixed"]:return float(norm.logpdf(p["b"],0,2).sum())
 z=float(lognorm.logpdf(p["a"],.5,scale=1).sum())
 if cfg["case"]=="3PL":z+=float(norm.logpdf(p["b"],0,2).sum()+beta.logpdf(p["c"],2,8).sum())
 return z
def function(cfg,model,x,nodes,weights):
 a=np.asarray(x,float);missing=~np.isfinite(a);coded=np.where(missing,-1,a).astype(int);patterns,freq=np.unique(coded,axis=0,return_counts=True)
 selections=[(np.flatnonzero(patterns[:,j]>=0),patterns[patterns[:,j]>=0,j])for j in range(cfg["J"])];logweights=np.log(weights)
 selected_logp=[None]*cfg["J"]
 # Complete row gathers plus ufunc masks avoid advanced-index read/write copies.
 all_categories=[np.maximum(patterns[:,j],0)for j in range(cfg["J"])]
 observed=[(patterns[:,j]>=0)[:,None]for j in range(cfg["J"])]
 cached_parameters=None;cached_logp=None
 def ll(v):
  nonlocal cached_parameters,cached_logp
  apply(cfg,model,v)
  if cfg["case"]in("1PL_fixed","1PL_common","2PL","3PL"):
   from core.irt_binary_patterns import _log_probability
   b=blocks(cfg,v);parameters=np.ascontiguousarray(np.stack((b["a"],b["b"],b["c"])),dtype=np.float64)
   changed=np.ones(cfg["J"],bool)if cached_parameters is None else np.any(parameters.view(np.uint64)!=cached_parameters.view(np.uint64),axis=0)
   if np.any(changed):
    lp,lq=_log_probability(nodes,dict(a=b["a"][changed],b=b["b"][changed],c=b["c"][changed],d=np.ones(int(changed.sum()))))
    if cached_logp is None:cached_logp=np.empty((len(nodes),cfg["J"],2))
    cached_logp[:,changed,:]=np.stack((lq,lp),axis=-1);cached_parameters=parameters.copy()
    for j in np.flatnonzero(changed):
     selected_logp[j]=cached_logp[:,j,:][:,all_categories[j]].T
   logp=cached_logp
  else:
   p=np.asarray(model.probability(nodes[:,None]),float)
   if p.shape!=(len(nodes),cfg["J"],cfg["n_categories"])or not np.isfinite(p).all()or np.any(p<0):raise ValueError("Invalid probabilities; no clipping")
   with np.errstate(divide="ignore"):logp=np.log(p)
  logs=np.zeros((len(patterns),len(nodes)))
  for j in range(cfg["J"]):
   if cfg["case"]in("1PL_fixed","1PL_common","2PL","3PL"):
    np.add(logs,selected_logp[j],out=logs,where=observed[j])
   else:
    obs,categories=selections[j];logs[obs]+=logp[:,j,:][:,categories].T
  return float(freq@logsumexp(logs+logweights,axis=1))
 def posterior(v):return ll(v)+prior(cfg,v)
 posterior.loglik=ll
 return posterior
def information(cfg,model,x,nodes,weights,center):
 fun=function(cfg,model,x,nodes,weights);scores=[]
 for step in(1e-5,5e-6):
  g=[]
  for i in range(len(center)):
   h=step*max(1,abs(center[i]));u=center.copy();l=center.copy();u[i]+=h;l[i]-=h;g.append((fun(u)-fun(l))/(2*h*len(x)))
  scores.append(max(abs(np.asarray(g))))
 rec=dict(preflight=bool(max(scores)<=1e-5),center=center.tolist(),score_per_person=float(max(scores)),common_logLik=fun.loglik(center),common_logPrior=prior(cfg,center),common_objective=fun(center))
 if rec["preflight"]:
  H1=hessian(fun,center,.01);H2=hessian(fun,center,.005);I=-(4*H2-H1)/3;ev=np.linalg.eigvalsh(I);sc=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(sc[:,None]*sc[None,:])));rec.update(condition=float(ev[-1]/ev[0])if ev[0]>0 else None,information_stability=stability)
  rec["preflight"]=bool(ev[0]>0 and ev[-1]/ev[0]<=1e8 and stability<=.001)
  if rec["preflight"]:
   cov=np.linalg.inv(I);rec.update(covariance=cov.tolist(),SE=np.sqrt(np.diag(cov)).tolist())
 apply(cfg,model,center);p=np.asarray(model.probability(nodes[:,None]),float)
 if p.ndim==2:p=np.stack((1-p,p),-1)
 rec["probability"]=p.tolist();return rec
