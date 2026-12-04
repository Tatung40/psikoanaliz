"""Exact categorical fixed-grid likelihood and full physical joint derivatives."""
import numpy as np
from scipy.special import logsumexp
from validation.global_output_batch5.joint_kernel import hessian
def specification(model_name,model,pattern):
 p=np.asarray(pattern,bool);J,q=p.shape;C=int(np.asarray(model.n_categories).ravel()[0])
 if q!=2 or not np.all(p.sum(1)==1):raise ValueError("Pure2D pattern required")
 if model_name=="NRM":
  a=np.asarray(model.parameters["slopes"]);d=np.asarray(model.parameters["intercepts"])
  blocks=np.array([np.r_[a[j,1:,np.flatnonzero(p[j])[0]],d[j,1:]]for j in range(J)])
 else:
  a=np.asarray(model.parameters["discrimination"]);b=np.asarray(model.parameters["thresholds"if model_name=="GRM"else"steps"])
  blocks=np.array([np.r_[a[j,p[j]],b[j]]if model_name!="PCM"else b[j]for j in range(J)])
 return blocks,C
def apply_parameters(model,name,pattern,v):
 p=np.asarray(pattern,bool);J,q=p.shape;C=int(np.asarray(model.n_categories).ravel()[0])
 B=2*(C-1)if name=="NRM"else C-1+int(name!="PCM");blocks=np.asarray(v[:-1]).reshape(J,B)
 if name=="NRM":
  a=np.zeros((J,C,q));d=np.zeros((J,C))
  for j in range(J):a[j,1:,np.flatnonzero(p[j])[0]]=blocks[j,:C-1];d[j,1:]=blocks[j,C-1:]
  model.set_parameters(slopes=a,intercepts=d)
 else:
  a=p.astype(float)if name=="PCM"else p*blocks[:,0,None];b=blocks if name=="PCM"else blocks[:,1:]
  if name=="GRM"and np.any(np.diff(b,axis=1)<=0):raise ValueError("Unordered thresholds")
  model.set_parameters(discrimination=a,**{"thresholds"if name=="GRM"else"steps":b})
def joint_function(model,name,x,pattern,nodes,weights):
 x=np.asarray(x)
 if x.dtype.kind not in"iu"or x.ndim!=2:raise ValueError("Integer category codes required")
 patterns,freq=np.unique(x,axis=0,return_counts=True);C=int(np.asarray(model.n_categories).ravel()[0])
 if np.any(patterns<0)or np.any(patterns>=C):raise ValueError("Invalid categories")
 indicator=np.eye(C)[patterns].reshape(len(patterns),-1)
 def evaluate(v):
  apply_parameters(model,name,pattern,v);p=np.asarray(model.probability(nodes),float)
  if p.shape!=(len(nodes),x.shape[1],C)or not np.isfinite(p).all()or np.any(p<=0):raise ValueError("Invalid native probabilities; no clipping")
  rho=float(v[-1])
  if not abs(rho)<1:raise ValueError("Invalid rho")
  S=np.array([[1.,rho],[rho,1.]])
  ratio=-.5*np.linalg.slogdet(S)[1]-.5*np.sum((nodes@np.linalg.inv(S)-nodes)*nodes,axis=1)
  lm=np.log(weights)+ratio;lm-=logsumexp(lm)
  logs=indicator@np.log(p).reshape(len(nodes),-1).T
  return float(freq@logsumexp(logs+lm,axis=1))
 return evaluate
