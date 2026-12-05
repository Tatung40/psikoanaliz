"""Exact observed-response GH15^q contraction. -1 means omitted response, never a category."""
from collections import OrderedDict
import numpy as np
from scipy.special import logsumexp
from validation.global_output_batch5.joint_kernel import hessian
PAIRS=((0,1),(0,2),(1,2))
def pairs(q):return tuple((a,b)for a in range(q)for b in range(a+1,q))
def covariance(r):
 q=2 if len(r)==1 else 3
 S=np.eye(q)
 for z,(a,b)in zip(r,pairs(q)):S[a,b]=S[b,a]=z
 if np.linalg.eigvalsh(S)[0]<=0:raise ValueError("Non-PD latent covariance")
 return S
def specification(name,model,pattern):
 p=np.asarray(pattern,bool);J,q=p.shape
 if q not in(2,3)or not np.all(p.sum(1)==1):raise ValueError("Pure2D/3D required")
 if name in("Rasch","2PL"):
  a=np.asarray(model.parameters["slopes"]);d=np.asarray(model.parameters["intercepts"])
  return np.array([[d[j]]if name=="Rasch"else[a[j,p[j]][0],d[j]]for j in range(J)]),2
 if name=="NRM":
  if q!=2:raise ValueError("3D nominal excluded")
  C=int(np.asarray(model.n_categories).ravel()[0]);a=np.asarray(model.parameters["slopes"]);d=np.asarray(model.parameters["intercepts"])
  return np.array([np.r_[a[j,1:,np.flatnonzero(p[j])[0]],d[j,1:]]for j in range(J)]),C
 a=np.asarray(model.parameters["discrimination"]);b=np.asarray(model.parameters["thresholds"if name=="GRM"else"steps"])
 return np.array([b[j]if name=="PCM"else np.r_[a[j,p[j]],b[j]]for j in range(J)]),int(np.asarray(model.n_categories).ravel()[0])
def apply_parameters(model,name,pattern,v):
 p=np.asarray(pattern,bool);J,q=p.shape;binary=name in("Rasch","2PL")
 C=2 if binary else int(np.asarray(model.n_categories).ravel()[0]);B=(1 if name=="Rasch"else 2)if binary else 2*(C-1)if name=="NRM"else C-1+int(name!="PCM")
 b=np.asarray(v[:-len(pairs(q))]).reshape(J,B)
 if name=="NRM":
  a=np.zeros((J,C,q));d=np.zeros((J,C))
  for j in range(J):a[j,1:,np.flatnonzero(p[j])[0]]=b[j,:C-1];d[j,1:]=b[j,C-1:]
  model.set_parameters(slopes=a,intercepts=d)
 elif binary:
  a=p.astype(float)if name=="Rasch"else p*b[:,0,None];d=b[:,0]if name=="Rasch"else b[:,1]
  model.set_parameters(slopes=a,intercepts=d)
 else:
  a=p.astype(float)if name=="PCM"else p*b[:,0,None];steps=b if name=="PCM"else b[:,1:]
  if name=="GRM"and np.any(np.diff(steps,axis=1)<=0):raise ValueError("Unordered thresholds")
  model.set_parameters(discrimination=a,**{"thresholds"if name=="GRM"else"steps":steps})
def probability(model,nodes):
 p=np.asarray(model.probability(nodes),float)
 if p.ndim==2:p=np.stack((1-p,p),axis=-1)
 if not np.isfinite(p).all()or np.any(p<=0):raise ValueError("Invalid probability, no clipping")
 return p
def joint_function(model,name,x,pattern,nodes,weights,center):
 x=np.asarray(x);p=np.asarray(pattern,bool);center=np.asarray(center,float);J=x.shape[1];blocks,C=specification(name,model,p);B=blocks.shape[1]
 if x.dtype.kind not in"iu"or np.any(x< -1)or np.any(x>=C):raise ValueError("Integer observed categories required")
 patterns,freq=np.unique(x,axis=0,return_counts=True);N=len(patterns)
 Q=p.shape[1];R=len(pairs(Q));points=[np.unique(nodes[:,q])for q in range(Q)]
 if any(len(u)!=15 for u in points)or len(nodes)!=15**Q:raise ValueError("GH15^3 required")
 idx=np.column_stack([np.searchsorted(points[q],nodes[:,q])for q in range(Q)])
 flat=np.ravel_multi_index(idx.T,(15,)*Q);order=np.argsort(flat)
 if not np.array_equal(np.sort(flat),np.arange(15**Q)):raise ValueError("Cartesian quadrature required")
 diagonal=np.column_stack(points);apply_parameters(model,name,p,center)
 full=probability(model,nodes);small=probability(model,diagonal)
 reconstruction=np.stack([small[idx[:,np.flatnonzero(p[j])[0]],j,:]for j in range(J)],axis=1)
 pure_error=float(np.max(abs(full-reconstruction)))
 if pure_error>1e-10:raise ValueError("Pure-item full probability identity failed")
 log0=np.log(small);logs0=np.zeros((N,len(nodes)))
 for j in range(J):
  observed=patterns[:,j]>=0;logs0[observed]+=log0[idx[:,np.flatnonzero(p[j])[0]],j,:][:,patterns[observed,j]].T
 def logmass(r):
  S=covariance(r);lm=np.log(weights)-.5*np.linalg.slogdet(S)[1]-.5*np.sum((nodes@np.linalg.inv(S)-nodes)*nodes,axis=1)
  return lm-logsumexp(lm)
 lm0=logmass(center[-R:]);norm=logsumexp(logs0+lm0,axis=1);post=np.exp(logs0+lm0-norm[:,None]);LL0=float(freq@norm)
 cache=OrderedDict()
 def marginal(r,dims):
  key=(np.asarray(r,float).tobytes(),dims)
  if key in cache:return cache[key]
  W=(post*np.exp(logmass(r)-lm0)[None,:])[:,order].reshape((N,)+(15,)*Q)
  m=W.sum(axis=tuple(1+q for q in range(Q)if q not in dims))
  cache[key]=m
  if len(cache)>128:cache.popitem(last=False)
  return m
 baseblocks=center[:-R].reshape(J,B)
 def direct(v):
  apply_parameters(model,name,p,v);trace=probability(model,nodes);logs=np.zeros((N,len(nodes)))
  for j in range(J):
   observed=patterns[:,j]>=0;logs[observed]+=np.log(trace[:,j,:][:,patterns[observed,j]]).T
  return float(freq@logsumexp(logs+logmass(v[-R:]),axis=1))
 def evaluate(v):
  v=np.asarray(v,float);bs=v[:-R].reshape(J,B);changed=np.flatnonzero(np.any(bs!=baseblocks,axis=1));dims=tuple(sorted({int(np.flatnonzero(p[j])[0])for j in changed}))
  if len(dims)>2:return direct(v)
  deltas={q:np.zeros((N,15))for q in dims}
  if len(changed):
   apply_parameters(model,name,p,v);lp=np.log(probability(model,diagonal))
   for j in changed:
    q=int(np.flatnonzero(p[j])[0]);observed=patterns[:,j]>=0;deltas[q][observed]+=(lp[:,j,:]-log0[:,j,:])[:,patterns[observed,j]].T
  M=marginal(v[-R:],dims)
  if not dims:z=M
  elif len(dims)==1:z=np.einsum("ni,ni->n",M,np.exp(deltas[dims[0]]))
  else:z=np.einsum("nij,ni,nj->n",M,np.exp(deltas[dims[0]]),np.exp(deltas[dims[1]]),optimize=True)
  if np.any(z<=0)or not np.isfinite(z).all():raise ValueError("Invalid contraction")
  return LL0+float(freq@np.log(z))
 evaluate.direct=direct;evaluate.pure_error=pure_error;evaluate.diagonal_probability=small
 return evaluate
