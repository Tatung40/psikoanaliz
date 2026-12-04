"""Full joint observed-likelihood derivatives; no calibration or inference claims."""
import numpy as np
from scipy.special import logsumexp
def joint_function(model,x,nodes,weights,free_slopes=False):
 patterns,f=np.unique(x,axis=0,return_counts=True);base=np.asarray(model.parameters["intercepts"],float)
 base_slopes=np.asarray(model.parameters["slopes"],float).copy();active=np.flatnonzero(base_slopes.ravel()!=0);K=x.shape[1]
 def evaluate(v):
  if free_slopes:
   slopes=base_slopes.copy();slopes.ravel()[active]=v[:K];model.set_parameters(slopes=slopes,intercepts=np.asarray(v[K:-1],float))
  else:model.set_parameters(intercepts=np.asarray(v[:-1],float))
  p=np.asarray(model.probability(nodes),float)
  if p.ndim==2:p=np.stack((1-p,p),axis=-1)
  if not np.isfinite(p).all()or np.any(p<=0):raise ValueError("Nonpositive probability; no clipping")
  rho=float(v[-1])
  if not abs(rho)<1:raise ValueError("Invalid correlation")
  S=np.array([[1.,rho],[rho,1.]])
  ratio=-.5*np.linalg.slogdet(S)[1]-.5*np.sum((nodes@np.linalg.inv(S)-nodes)*nodes,axis=1)
  lm=np.log(weights)+ratio;lm-=logsumexp(lm)
  ll=np.zeros((len(patterns),len(nodes)))
  for j in range(x.shape[1]):ll+=np.log(p[:,j,:][:,patterns[:,j]]).T
  return float(f@logsumexp(ll+lm,axis=1))
 return evaluate
def hessian(fun,v,scale):
 n=len(v);h=scale*np.maximum(abs(v),.1);H=np.empty((n,n));z=fun(v)
 for i in range(n):
  u=v.copy();l=v.copy();u[i]+=h[i];l[i]-=h[i];H[i,i]=(fun(u)-2*z+fun(l))/h[i]**2
  for j in range(i):
   pp=v.copy();pm=v.copy();mp=v.copy();mm=v.copy()
   pp[i]+=h[i];pp[j]+=h[j];pm[i]+=h[i];pm[j]-=h[j];mp[i]-=h[i];mp[j]+=h[j];mm[i]-=h[i];mm[j]-=h[j]
   H[i,j]=H[j,i]=(fun(pp)-fun(pm)-fun(mp)+fun(mm))/(4*h[i]*h[j])
 return H
