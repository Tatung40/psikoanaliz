"""Exact fixed-grid TAM MML target: unnormalized normal density times grid width."""
import time
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
def contrast(n):return np.vstack((np.eye(n-1),-np.ones(n-1)))
def evaluate(v,x,X,K=3,gradient=False):
 nodes=np.linspace(-6,6,61);width=.2;N,L=x.shape;D=X.shape[1]
 tau=contrast(K)@v[D:D+K-1];mu=v[-2];variance=np.exp(v[-1]);eta=X@v[:D]
 category=np.arange(K+1);features=-np.vstack((np.zeros(K-1),np.cumsum(contrast(K),axis=0)))
 logits=(nodes[:,None,None]-eta[None,:,None])*category-np.r_[0,np.cumsum(tau)]
 logp=logits-logsumexp(logits,axis=2,keepdims=True);prob=np.exp(logp)
 observed=np.isfinite(x);y=np.where(observed,x,0).astype(int);logs=np.zeros((N,61))
 for j in range(L):logs+=logp[:,j,y[:,j]].T*observed[:,j,None]
 # Do not normalize density over the truncated grid: actual TAM likelihood includes width.
 logw=np.log(width)-.5*(np.log(2*np.pi*variance)+(nodes-mu)**2/variance)
 joint=logs+logw;norm=logsumexp(joint,axis=1);value=float(norm.sum())
 if not gradient:return value
 post=np.exp(joint-norm[:,None]);mean=prob@category
 residual=(y[:,None,:]-mean[None,:,:])*observed[:,None,:]
 g=np.zeros((N,61,len(v)));g[:,:,:D]=-residual@X
 for k in range(K-1):
  ef=prob@features[:,k]
  g[:,:,D+k]=((features[y,k][:,None,:]-ef[None,:,:])*observed[:,None,:]).sum(2)
 g[:,:,-2]=(nodes-mu)/variance
 g[:,:,-1]=.5*((nodes-mu)**2/variance-1)
 return value,np.einsum("nq,nqk->k",post,g)
def information(v,x,X):
 def H(step):
  scale=np.maximum(abs(v),.1);cols=[]
  for k in range(len(v)):
   e=np.eye(len(v))[k]*step*scale[k]
   cols.append(-(evaluate(v+e,x,X,gradient=True)[1]-evaluate(v-e,x,X,gradient=True)[1])/(2*step*scale[k]))
  z=np.array(cols).T;return(z+z.T)/2
 A=H(.001);B=H(.0005);H=(4*B-A)/3;e=np.linalg.eigvalsh(H);s=np.sqrt(abs(np.diag(H)))
 stable=float(np.max(abs(A-B)/np.outer(s,s)));score=float(np.max(abs(evaluate(v,x,X,gradient=True)[1]))/len(x))
 passed=bool(e[0]>0 and e[-1]/e[0]<=1e8 and stable<=.001 and score<=1e-5)
 return dict(passed=passed,Hessian=H.tolist(),covariance=np.linalg.inv(H).tolist()if e[0]>0 else None,condition=float(e[-1]/e[0]),stability=stable,score_per_person=score)
def fit(x,X,initial,max_CPU=30):
 start=time.process_time()
 def fun(v):
  if time.process_time()-start>max_CPU:raise TimeoutError("Prospective single MML pilot CPU bound")
  value,g=evaluate(v,x,X,gradient=True);return-value,-g
 bounds=[(None,None)]*(len(initial)-1)+[(np.log(.001),None)]
 opt=minimize(fun,initial,jac=True,method="L-BFGS-B",bounds=bounds,options=dict(maxiter=200,ftol=1e-14,gtol=1e-8,maxls=30))
 return dict(center=opt.x.tolist(),converged=bool(opt.success),iterations=int(opt.nit),message=str(opt.message),logLik=evaluate(opt.x,x,X),initial_logLik=evaluate(initial,x,X),CPU_seconds=time.process_time()-start)
