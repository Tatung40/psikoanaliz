"""Preregistered exact PCM observed information; all free cross blocks and observed masks."""
import numpy as np
from scipy.special import logsumexp,softmax
def prepare(x):
 a=np.asarray(x,float)
 if a.ndim!=2 or a.shape[1]!=8 or np.isinf(a).any()or not np.isin(a[np.isfinite(a)],range(4)).all():raise ValueError("Invalid response categories")
 patterns,freq=np.unique(np.where(np.isfinite(a),a,-1).astype(int),axis=0,return_counts=True)
 masks=patterns>=0
 groups=[]
 for m in np.unique(masks,axis=0):
  rows=np.flatnonzero(np.all(masks==m,axis=1));idx=np.flatnonzero(np.repeat(m,3));groups.append((rows,idx,m))
 indicators=np.stack([patterns>=k for k in(1,2,3)],axis=2).reshape(len(patterns),24)
 return patterns,freq,masks,groups,indicators
def evaluate(v,ctx,nodes,w,full=True):
 patterns,freq,masks,groups,indicators=ctx
 b=np.asarray(v,float).reshape(8,3)
 eta=nodes[:,None,None]*np.arange(4)[None,None,:]-np.pad(np.cumsum(b,axis=1),((0,0),(1,0)))[None,:,:]
 lp=eta-logsumexp(eta,axis=2,keepdims=True);p=np.exp(lp)
 logs=np.zeros((len(patterns),len(nodes)))
 for j in range(8):
  obs=masks[:,j];logs[obs]+=lp[:,j,patterns[obs,j]].T
 z=logs+np.log(w);normal=logsumexp(z,axis=1);W=np.exp(z-normal[:,None])
 tails=np.stack([p[:,:,k:].sum(2)for k in(1,2,3)],axis=2);M=tails.reshape(len(nodes),24)
 scores=(W@M-indicators)*np.repeat(masks,3,axis=1)
 g=freq@scores;ll=float(freq@normal)
 if not full:return ll,g
 I=np.zeros((24,24));ix=np.maximum.outer(np.arange(3),np.arange(3))
 for rows,idx,mask in groups:
  if not len(idx):continue
  f=freq[rows];post=W[rows];ws=f@post;mm=M[:,idx];mean=post@mm
  local=-(mm.T@(ws[:,None]*mm))+mean.T@(f[:,None]*mean)
  lookup={int(k):i for i,k in enumerate(idx)}
  for j in np.flatnonzero(mask):
   q=tails[:,j,:];C=q[:,ix]-q[:,:,None]*q[:,None,:];block=np.einsum("q,qij->ij",ws,C)
   jj=[lookup[int(k)]for k in range(j*3,j*3+3)];local[np.ix_(jj,jj)]+=block
  I[np.ix_(idx,idx)]+=local
 return ll,g,(I+I.T)/2,p
def information(v,x,nodes,w):
 ctx=prepare(x);v=np.asarray(v,float);ll,g,I,p=evaluate(v,ctx,nodes,w)
 ev=np.linalg.eigvalsh(I);out=dict(center=v.tolist(),score_per_person=float(np.max(abs(g))/len(x)),common_logLik=ll,common_logPrior=0.,common_objective=ll,probability=p.tolist(),preflight=False)
 if ev[0]<=0:return dict(out,error="Observed information is not positive definite")
 condition=float(ev[-1]/ev[0]);mats=[]
 for step in(1e-4,5e-5):
  columns=[]
  for k in range(24):
   h=step*max(1,abs(v[k]));delta=np.zeros(24);delta[k]=h
   columns.append(-(evaluate(v+delta,ctx,nodes,w,False)[1]-evaluate(v-delta,ctx,nodes,w,False)[1])/(2*h))
  mats.append(np.column_stack(columns))
 scale=np.sqrt(np.diag(I));den=np.outer(scale,scale)
 stability=float(np.max(abs(mats[0]-mats[1])/den));richardson=(4*mats[1]-mats[0])/3
 identity=float(np.max(abs(I-richardson)/den))
 out.update(condition=condition,information_stability=stability,Louis_Richardson_identity=identity,information=I.tolist())
 out["preflight"]=bool(out["score_per_person"]<=1e-5 and condition<=1e8 and stability<=.001 and identity<=.001 and np.max(abs(v))<5.9999)
 if out["preflight"]:
  C=np.linalg.inv(I);out.update(covariance=C.tolist(),SE=np.sqrt(np.diag(C)).tolist())
 return out
