"""Conditional C4 RSM residual transformation; no fit, p-value or coverage certificate."""
import numpy as np
from scipy.special import softmax
def statistics(adjusted_theta,score,tau):
 t=np.asarray(adjusted_theta,float);y=np.asarray(score,float);tau=np.asarray(tau,float)
 if t.ndim!=1 or y.shape!=t.shape or tau.shape!=(3,)or not np.isfinite(tau).all()or np.max(abs(tau))>6:raise ValueError("C4 conditional residual scope")
 observed=np.isfinite(y)
 if not observed.any():raise ValueError("No observed response")
 t=t[observed];y=y[observed]
 if not np.isfinite(t).all()or np.max(abs(t))>12 or not np.array_equal(y,y.astype(int))or np.any(y<0)or np.any(y>3):raise ValueError("Invalid conditional observations")
 k=np.arange(4);p=softmax(t[:,None]*k-np.r_[0,np.cumsum(tau)],axis=1)
 mean=p@k;centered=k[None,:]-mean[:,None];var=(p*centered**2).sum(1);fourth=(p*centered**4).sum(1)
 if np.any(var<=0)or not np.isfinite(var).all():raise ValueError("Degenerate conditional variance")
 residual=(y-mean)**2;n=len(y);outfit=float(np.mean(residual/var));infit=float(np.sum(residual)/np.sum(var))
 qout=float(np.sum(fourth/var**2)/n**2-1/n);qin=float(np.sum(fourth-var**2)/np.sum(var)**2)
 if min(qout,qin)<=0 or not np.isfinite([qout,qin]).all():raise ValueError("Undefined standardizing variance")
 qo=np.sqrt(qout);qi=np.sqrt(qin)
 return dict(infit=infit,outfit=outfit,infit_ZSTD=float((np.cbrt(infit)-1)*3/qi+qi/3),
  outfit_ZSTD=float((np.cbrt(outfit)-1)*3/qo+qo/3),n=n)
