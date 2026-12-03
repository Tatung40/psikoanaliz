"""Full-information GPCM weighted-likelihood derivatives; no fitting or priors."""
import numpy as np
from scipy.special import logsumexp

def objective(theta,responses,slopes,steps):
 t=np.asarray(theta,float);a=np.asarray(slopes,float);b=np.asarray(steps,float);x=np.asarray(responses,float)
 q=len(t);I=np.zeros((q,q));J=np.zeros((q,q,q));K=np.zeros((q,q,q,q));g=np.zeros(q);loss=0.
 for y,ai,bi in zip(x,a,b):
  if not np.isfinite(y)or y<0:continue
  eta=np.r_[0.,np.cumsum(ai@t-ai.sum()*bi)]
  lp=eta-logsumexp(eta);p=np.exp(lp);c=np.arange(len(p));mean=p@c;z=c-mean
  v=p@(z*z);third=p@(z**3);fourth=p@(z**4)-3*v*v;outer=np.outer(ai,ai)
  loss-=lp[int(y)];g+=ai*(mean-y);I+=v*outer
  for r in range(q):
   J[:,:,r]+=third*ai[r]*outer
   for s in range(q):K[:,:,r,s]+=fourth*ai[r]*ai[s]*outer
 eig=np.linalg.eigvalsh(I)
 if not np.isfinite(eig).all()or eig[0]<=0 or eig[-1]/eig[0]>1e8:raise ValueError("Rank-deficient/ill-conditioned observed-item information")
 inv=np.linalg.inv(I);loss-=.5*np.linalg.slogdet(I)[1];H=I.copy()
 for r in range(q):
  g[r]-=.5*np.trace(inv@J[:,:,r])
  for s in range(q):H[r,s]-=.5*(np.trace(inv@K[:,:,r,s])-np.trace(inv@J[:,:,s]@inv@J[:,:,r]))
 return float(loss),g,(H+H.T)/2

def estimate(responses,slopes,steps):
 from scipy.optimize import minimize
 q=slopes.shape[1]
 result=minimize(lambda t:objective(t,responses,slopes,steps)[:2],np.zeros(q),jac=True,method="L-BFGS-B",bounds=[(-6.,6.)]*q,options=dict(ftol=1e-12,gtol=1e-9,maxiter=200,maxls=30))
 value,g,H=objective(result.x,responses,slopes,steps)
 residual=float(max(abs(result.x-np.clip(result.x-g,-6,6))));eig=np.linalg.eigvalsh(H)
 valid=bool(result.success and residual<=1e-5 and max(abs(result.x))<6-1e-4 and eig[0]>0 and eig[-1]/eig[0]<=1e8)
 covariance=np.linalg.inv(H) if valid else np.full((q,q),np.nan)
 return dict(theta=result.x,covariance=covariance,objective=value,gradient=g,KKT=residual,valid=valid,optimizer_status=int(result.status),optimizer_message=str(result.message),iterations=int(result.nit))
