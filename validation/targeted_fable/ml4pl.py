"""Exact observed-data 4PL MAP information (MAP4PL_PROTOCOL.json). v=[a(J),b(J),c(J),d(J)]."""
import numpy as np
from scipy.special import logsumexp,expit
from scipy.stats import norm,lognorm,beta
def prepare(x):
 a=np.asarray(x,float)
 if a.ndim!=2 or np.isinf(a).any()or not np.isin(a[np.isfinite(a)],(0,1)).all():raise ValueError("binary")
 p,f=np.unique(np.where(np.isfinite(a),a,-1).astype(int),axis=0,return_counts=True);return p,f.astype(float)
def prior(v,J):
 a,b,c,d=v.reshape(4,J);s=.5
 lp=float(lognorm.logpdf(a,s,scale=1).sum()+norm.logpdf(b,0,2).sum()+beta.logpdf(c,2,8).sum()+beta.logpdf(d,8,2).sum())
 g=np.r_[-np.log(a)/(a*s*s)-1/a,-b/4,1/c-7/(1-c),7/d-1/(1-d)]
 h=np.r_[(np.log(a)-1)/(a*a*s*s)+1/(a*a),np.full(J,-.25),-1/c**2-7/(1-c)**2,-7/d**2-1/(1-d)**2]
 return lp,g,h
def evaluate(v,ctx,nodes,w,full=True,estimation="MAP"):
 pat,freq=ctx;R,J=pat.shape;v=np.asarray(v,float);a,b,c,d=v.reshape(4,J);D=d-c
 t=nodes[:,None]-b[None,:];F=expit(a*t);P=c+D*F;Q=1-P;g=F*(1-F);h=g*(1-2*F)
 obs=pat>=0;y=np.where(obs,pat,0).astype(float)
 logs=y@np.log(P).T+(obs&(pat==0)).astype(float)@np.log(Q).T
 z=logs+np.log(w)[None,:];norm_=logsumexp(z,axis=1);W=np.exp(z-norm_[:,None]);ll=float(freq@norm_)
 lp,gp,hp=prior(v,J)if estimation=="MAP"else(0.,np.zeros(len(v)),np.zeros(len(v)))
 G=np.stack([D*g*t,-D*g*a,1-F,F],axis=-1)                 # Q,J,4 : dP/d(a,b,c,d)
 wf=freq[:,None]*W
 r=(y[:,None,:]-P[None])/(P*Q)[None]*obs[:,None,:]          # R,Q,J score multiplier
 Wr=np.einsum("rq,rqj->qj",wf,r)
 gi=np.einsum("qj,qjk->jk",Wr,G)                           # J,4
 grad=gi.T.ravel()+gp
 if not full:return ll,lp,grad
 # E(-H_c): -H_c = -r*H_P + [y/P^2+(1-y)/Q^2] G G^T on observed items
 Wobs1=np.einsum("rq,rj->qj",wf,y*obs);Wobs0=np.einsum("rq,rj->qj",wf,(1-y)*obs)
 curv=Wobs1/P**2+Wobs0/Q**2                                  # Q,J
 E=np.zeros((4*J,4*J))
 HP=np.zeros((len(nodes),J,4,4))
 HP[...,0,0]=D*h*t*t;HP[...,0,1]=HP[...,1,0]=-D*(a*h*t+g);HP[...,1,1]=D*h*a*a
 HP[...,0,2]=HP[...,2,0]=-g*t;HP[...,0,3]=HP[...,3,0]=g*t;HP[...,1,2]=HP[...,2,1]=a*g;HP[...,1,3]=HP[...,3,1]=-a*g
 blk=np.einsum("qj,qjkl->jkl",curv,np.einsum("qjk,qjl->qjkl",G,G))-np.einsum("qj,qjkl->jkl",Wr,HP)
 for j in range(J):
  ix=np.arange(4)*J+j;E[np.ix_(ix,ix)]+=blk[j]
 S=np.einsum("rqj,qjk->rqkj",r,G).reshape(R,len(nodes),4*J)   # index k*J+j
 m=np.einsum("rq,rqi->ri",W,S)
 C=np.einsum("rq,rqi,rqj->ij",wf,S,S)-np.einsum("r,ri,rj->ij",freq,m,m)
 I=E-C-np.diag(hp)
 return ll,lp,grad,(I+I.T)/2,P
def information(v,x,nodes,w,estimation="MAP"):
 ctx=prepare(x);v=np.asarray(v,float);p=len(v);J=p//4
 ll,lp,g,I,P=evaluate(v,ctx,nodes,w,estimation=estimation)
 out=dict(center=v.tolist(),score_per_person=float(np.max(abs(g))/len(x)),common_logLik=ll,common_logPrior=lp,common_objective=ll+lp,probability=P.tolist(),preflight=False)
 ev=np.linalg.eigvalsh(I)
 if ev[0]<=0:return dict(out,error="not PD")
 mats=[]
 for step in(1e-4,5e-5):
  cols=[]
  for k in range(p):
   hh=step*max(1,abs(v[k]));dd=np.zeros(p);dd[k]=hh
   cols.append(-(evaluate(v+dd,ctx,nodes,w,False,estimation=estimation)[2]-evaluate(v-dd,ctx,nodes,w,False,estimation=estimation)[2])/(2*hh))
  mats.append(np.column_stack(cols))
 sc=np.sqrt(np.diag(I));den=np.outer(sc,sc);stab=float(np.max(abs(mats[0]-mats[1])/den));rich=(4*mats[1]-mats[0])/3;ident=float(np.max(abs(I-rich)/den))
 a,b,c,d=v.reshape(4,J);interior=bool(np.all((a>.1001)&(a<4.9999))and np.max(abs(b))<5.9999 and np.all((c>1e-4)&(c<.4999))and np.all((d>.5001)&(d<.9999))and np.all(d-c>.05))
 out.update(condition=float(ev[-1]/ev[0]),information_stability=stab,Louis_Richardson_identity=ident,interior=interior,information=I.tolist())
 out["preflight"]=bool(out["score_per_person"]<=1e-5 and out["condition"]<=1e8 and stab<=.001 and ident<=.001 and interior)
 if out["preflight"]:
  Cv=np.linalg.inv(I);out.update(covariance=Cv.tolist(),SE=np.sqrt(np.diag(Cv)).tolist())
 return out
