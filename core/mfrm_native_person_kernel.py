"""Canonical fixed-item RSM total-grid Warm roots, original scalar coordinates."""
import numpy as np
from scipy.special import softmax
def warm(eta,tau,mask):
 j=np.flatnonzero(int(mask)&(2**np.arange(len(eta))));eta=np.asarray(eta)[j];tau=np.asarray(tau);K=len(tau);totals=np.arange(len(j)*K+1);theta=np.zeros(len(totals));cats=np.arange(K+1);cum=np.r_[0,np.cumsum(tau)]
 def moments(theta):
  p=softmax((theta[:,None,None]-eta[None,:,None])*cats-cum,axis=2);mu=np.sum(p*cats,axis=2);delta=cats-mu[:,:,None];I=np.sum(np.sum(p*delta**2,axis=2),axis=1);third=np.sum(np.sum(p*delta**3,axis=2),axis=1);fourth=np.sum(np.sum(p*delta**4,axis=2)-3*np.sum(p*delta**2,axis=2)**2,axis=1)
  score=totals-mu.sum(1)+third/(2*I);H=-I+(fourth*I-third**2)/(2*I**2)
  return score,H,I
 for _ in range(200):
  g,H,I=moments(theta);step=g/H;theta-=np.clip(step,-1.,1.)
  if np.max(abs(step))<1e-10:break
 g,H,I=moments(theta)
 if not np.isfinite(theta).all()or np.any(abs(theta)>=12)or not np.isfinite(g).all()or np.max(abs(g))>1e-8 or np.any(I<=0):raise ValueError("Warm original-coordinate/interior/information gate")
 return dict(totals=totals,theta=theta,SE=1/np.sqrt(I),score=g)
