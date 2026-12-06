"""Full independent-form ML implicit covariance, ordinal GRM/GPCM only."""
import numpy as np
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
def trace(v,t,family):
 z=np.asarray(v).reshape(8,4);a=z[:,0,None,None];b=z[:,None,1:];t=np.asarray(t)[None,:,None]
 if family=="GPCM":
  logits=a*t*np.arange(4)[None,None,:]-a*np.pad(np.cumsum(z[:,1:],axis=1),((0,0),(1,0)))[:,None,:]
  p=np.exp(logits-logsumexp(logits,axis=2,keepdims=True));mu=np.sum(p*np.arange(4),axis=2,keepdims=True);var=np.sum(p*(np.arange(4)-mu)**2,axis=2,keepdims=True)
  dp=p*a*(np.arange(4)-mu);d2=p*a*a*((np.arange(4)-mu)**2-var)
 else:
  q=expit(a*(t-b));dq=a*q*(1-q);ddq=a*a*q*(1-q)*(1-2*q)
  pad=lambda v,left,right:np.concatenate([np.full((*v.shape[:2],1),left),v,np.full((*v.shape[:2],1),right)],axis=2)
  cum=pad(q,1.,0.);p=cum[:,:,:-1]-cum[:,:,1:];cum=pad(dq,0.,0.);dp=cum[:,:,:-1]-cum[:,:,1:];cum=pad(ddq,0.,0.);d2=cum[:,:,:-1]-cum[:,:,1:]
 return p,dp,d2
def objective_gradient(v,family,method,t,w):
 A,B=v[:2];z=(t-B)/A;p,dp,_=trace(v[2:34],z,family);q,_,_=trace(v[34:],t,family);r=p-q
 der=np.stack([dp*(-z/A)[None,:,None],-dp/A],axis=-1)
 if method=="HB":Q=np.sum(r*r*w[None,:,None])/32;g=2*np.sum(r[:,:,:,None]*der*w[None,:,None,None],axis=(0,1,2))/32
 else:r=np.sum(r*np.arange(4),axis=(0,2));der=np.sum(der*np.arange(4)[None,None,:,None],axis=(0,2));Q=np.sum(w*r*r);g=2*np.sum(w[:,None]*r[:,None]*der,axis=0)
 return float(Q),g
def derivative(v,family,method,t,w,h):
 scale=np.maximum(abs(v),.1);out=[]
 for i in range(len(v)):
  e=np.zeros(len(v));e[i]=h*scale[i]
  out.append((objective_gradient(v+e,family,method,t,w)[1]-objective_gradient(v-e,family,method,t,w)[1])/(2*e[i]))
 return np.array(out).T
def solve(center,V,family,method,t,w):
 b=np.mean(center[32:].reshape(8,4)[:,1:]-center[:32].reshape(8,4)[:,1:]);initial=np.array([1.,b])
 opt=minimize(lambda b:objective_gradient(np.r_[b,center],family,method,t,w),initial,jac=True,method="BFGS",options=dict(gtol=1e-12,maxiter=100))
 v=np.r_[opt.x,center];G1=derivative(v,family,method,t,w,.001);G2=derivative(v,family,method,t,w,.0005);G=(4*G2-G1)/3;H=(G[:,:2]+G[:,:2].T)/2;e=np.linalg.eigvalsh(H);D=-np.linalg.solve(H,G[:,2:]);C=D@V@D.T;Q,g=objective_gradient(v,family,method,t,w);stable=float(np.max(abs(G1-G2))/max(np.max(abs(G)),1e-300))
 passed=bool(opt.x[0]>0 and np.max(abs(g))<=1e-8 and e[0]>0 and e[-1]/e[0]<=1e8 and stable<=.001 and np.linalg.eigvalsh(C)[0]>0)
 return dict(passed=passed,AB=opt.x.tolist(),covariance=C.tolist(),SE=np.sqrt(np.diag(C)).tolist(),Jacobian=D.tolist(),gradient_max=float(np.max(abs(g))),condition=float(e[-1]/e[0]),stability=stable,optimizer_success=bool(opt.success))
