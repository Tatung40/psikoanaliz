"""Exact pure-factor nominal observed-data ML score; all 3375 correlated nodes retained."""
import numpy as np
from scipy.special import logsumexp
from validation.mega_scientific_closure_ii.joint_kernel import apply_parameters,probability,covariance
PAIRS=((0,1),(0,2),(1,2))
def objective(model,coded,pattern,nodes,weights):
 x=np.asarray(coded,int);pattern=np.asarray(pattern,bool);J=x.shape[1]
 if x.shape!=(350,12)or not np.array_equal(pattern,np.repeat(np.eye(3,dtype=bool),4,axis=0)):raise ValueError("Registered pure 3D profile required")
 if np.any(x< -1)or np.any(x>=4)or np.any(np.all(x<0,axis=1)):raise ValueError("Observed categories and informative rows required")
 patterns,freq=np.unique(x,axis=0,return_counts=True);N=len(patterns)
 pts=[np.unique(nodes[:,q])for q in range(3)]
 if any(len(a)!=15 for a in pts)or nodes.shape!=(3375,3):raise ValueError("Original GH15^3 required")
 idx=np.column_stack([np.searchsorted(pts[q],nodes[:,q])for q in range(3)])
 order=np.argsort(np.ravel_multi_index(idx.T,(15,15,15)));diag=np.column_stack(pts)
 groups=np.argmax(pattern,axis=1);lw=np.log(weights)
 def evaluate(v):
  v=np.asarray(v,float)
  if len(v)!=75:raise ValueError("Full 72 item plus 3 rho coordinates required")
  S=covariance(v[-3:]);inv=np.linalg.inv(S)
  apply_parameters(model,"NRM",pattern,v);small=probability(model,diag)
  lm=lw-.5*np.linalg.slogdet(S)[1]-.5*np.sum((nodes@inv-nodes)*nodes,axis=1);lm-=logsumexp(lm)
  logs=np.zeros((N,3375))
  for j in range(J):
   obs=patterns[:,j]>=0
   logs[obs]+=np.log(small[idx[:,groups[j]],j,:])[:,patterns[obs,j]].T
  norm=logsumexp(logs+lm,axis=1);post=np.exp(logs+lm-norm[:,None])*freq[:,None]
  tensor=post[:,order].reshape(N,15,15,15)
  marg={q:tensor.sum(axis=tuple(1+a for a in range(3)if a!=q))for q in range(3)}
  blocks=np.zeros((J,6))
  for j in range(J):
   q=groups[j];obs=patterns[:,j]>=0;M=marg[q][obs]
   indicator=np.eye(4)[patterns[obs,j]]
   difference=M.T@indicator-M.sum(axis=0)[:,None]*small[:,j,:]
   blocks[j,:3]=(pts[q][:,None]*difference[:,1:]).sum(axis=0)
   blocks[j,3:]=difference[:,1:].sum(axis=0)
  projected=nodes@inv
  density_score=np.column_stack([projected[:,a]*projected[:,b]-inv[a,b]for a,b in PAIRS])
  rho=post.sum(axis=0)@density_score-float(freq.sum())*(np.exp(lm)@density_score)
  return float(freq@norm),np.r_[blocks.ravel(),rho]
 return evaluate
