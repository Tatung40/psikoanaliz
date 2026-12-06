"""Prospective GH-MML pilot: full joint nuisance information, no public production activation."""
import itertools,time
import numpy as np
from scipy.special import logsumexp,roots_hermitenorm
from scipy.optimize import minimize
def contrast(n):
 return np.vstack([np.eye(n-1),-np.ones(n-1)])
def objective(v,x,X,K,gradient=False):
 P,L=x.shape;d=X.shape[1];beta=v[:d];tau=contrast(K)@v[d:d+K-1];mu=v[-2];sigma=np.exp(v[-1]/2)
 z,w=roots_hermitenorm(61);theta=mu+sigma*z;cats=np.arange(K+1)
 eta=X@beta;cum=np.r_[0,np.cumsum(tau)];logits=(theta[:,None,None]-eta[None,:,None])*cats[None,None,:]-cum
 lp=logits-logsumexp(logits,axis=2,keepdims=True);pr=np.exp(lp)
 obs=np.isfinite(x);y=np.where(obs,x,0).astype(int);logs=np.zeros((P,61))
 for j in range(L):logs+=lp[:,j,y[:,j]].T*obs[:,j,None]
 logpost=logs+np.log(w/np.sqrt(2*np.pi));norm=logsumexp(logpost,axis=1);value=float(norm.sum())
 if not gradient:return value
 post=np.exp(logpost-norm[:,None]);mu_c=(pr*cats).sum(2)
 resid=(y[:,None,:]-mu_c[None,:,:])*obs[:,None,:]
 g=np.zeros((P,61,len(v)));g[:,:,:d]=-resid@X;g[:,:,-2]=resid.sum(2);g[:,:,-1]=resid.sum(2)*(.5*sigma*z)[None,:]
 stepfeatures=-np.vstack([np.zeros(K-1),np.cumsum(contrast(K),axis=0)])
 # Feature is minus cumulative common thresholds for each observed category.
 for k in range(K-1):
  expected=(pr*stepfeatures[:,k]).sum(2)
  g[:,:,d+k]=((stepfeatures[y,k][:,None,:]-expected[None,:,:])*obs[:,None,:]).sum(2)
 return value,np.einsum("pq,pqk->k",post,g)
def information(v,x,X,K):
 scale=np.maximum(abs(v),.1);cols=[]
 def H(h):
  out=[]
  for i in range(len(v)):
   e=np.zeros(len(v));e[i]=h*scale[i]
   out.append(-(objective(v+e,x,X,K,True)[1]-objective(v-e,x,X,K,True)[1])/(2*e[i]))
  q=np.array(out).T;return(q+q.T)/2
 H1=H(.001);H2=H(.0005);H3=(4*H2-H1)/3;e=np.linalg.eigvalsh(H3)
 stable=float(np.max(abs(H1-H2))/max(np.max(abs(H3)),1e-300));score=float(np.max(abs(objective(v,x,X,K,True)[1]))/len(x))
 passed=bool(e[0]>0 and e[-1]/e[0]<=1e8 and score<=1e-5 and stable<=.001)
 return dict(passed=passed,Hessian=H3.tolist(),covariance=np.linalg.inv(H3).tolist()if e[0]>0 else None,condition=float(e[-1]/e[0]),stability=stable,score_per_person=score)
def fit(x,X,K,max_seconds=60):
 start=time.process_time();d=X.shape[1];v=np.r_[np.zeros(d),np.linspace(-.7,.7,K)[:-1],0.,0.]
 # Last threshold is minus sum of free thresholds; it is never independently optimized.
 lo=np.r_[np.full(d+K-1,-3.),-3.,-3.];hi=np.r_[np.full(d+K-1,3.),3.,2.]
 def f(v):
  if time.process_time()-start>max_seconds:raise TimeoutError("Native calibration prospective CPU budget")
  value,g=objective(v,x,X,K,True);return -value,-g
 result=minimize(f,v,jac=True,method="L-BFGS-B",bounds=list(zip(lo,hi)),options=dict(maxiter=300,ftol=1e-14,gtol=1e-8,maxls=30))
 point=result.x;__import__("pathlib").Path("validation-output/master/second_mfrm_pilot/NATIVE_CALIBRATION_RAW.json").write_text(__import__("json").dumps(dict(center=point.tolist(),optimizer_success=bool(result.success),optimizer_message=str(result.message),iterations=result.nit,CPU_seconds=time.process_time()-start,lower=lo.tolist(),upper=hi.tolist())));rec=information(point,x,X,K);rec.update(center=point.tolist(),logLik=objective(point,x,X,K),optimizer_success=bool(result.success),optimizer_message=str(result.message),iterations=result.nit,CPU_seconds=time.process_time()-start,interior=bool(np.all(point>lo+1e-4)and np.all(point<hi-1e-4)),lower=lo.tolist(),upper=hi.tolist())
 rec["passed"]=bool(rec["passed"]and rec["optimizer_success"]and rec["interior"]);return rec
