"""One shared observed-response joint information implementation, fixed coefficient point."""
import numpy as np
from validation.mega_scientific_closure.joint_kernel import specification,joint_function,hessian,pairs
def engine(name,p,C):
 from mirt.models.multidimensional import MultidimensionalModel
 from mirt.models.polytomous import GradedResponseModel,GeneralizedPartialCredit,NominalResponseModel
 J,Q=p.shape
 if name in("Rasch","2PL"):
  m=MultidimensionalModel(J,Q,model_type="confirmatory",loading_pattern=p);m.set_free_parameter_masks(dict(slopes=np.zeros_like(p)if name=="Rasch"else p,intercepts=np.ones(J,bool)))
 elif name=="NRM":
  m=NominalResponseModel(J,C,n_factors=Q);mask=np.broadcast_to(p[:,None,:],(J,C,Q)).copy();mask[:,0]=False;im=np.ones((J,C),bool);im[:,0]=False;m.set_free_parameter_masks(dict(slopes=mask,intercepts=im))
 else:
  m=(GradedResponseModel if name=="GRM"else GeneralizedPartialCredit)(J,C,n_factors=Q);field="thresholds"if name=="GRM"else"steps";m.set_free_parameter_masks(dict(discrimination=np.zeros_like(p)if name=="PCM"else p,**{field:np.ones((J,C-1),bool)}))
 return m
def evaluate(name,model,x,p,S,nodes,weights,loglik):
 J,Q=p.shape;b,C=specification(name,model,p);v=np.r_[b.ravel(),[S[i,j]for i,j in pairs(Q)]]
 a=np.asarray(x,float);mask=~np.isfinite(a);coded=np.where(mask,-1,a).astype(int)
 if np.any(np.isfinite(a)&(a!=np.floor(a)))or mask.all(0).any():raise ValueError("Invalid observed categories or empty items")
 fun=joint_function(model,name,coded,p,nodes,weights,v);identity=abs(fun(v)-loglik);scores=[]
 for step in(1e-5,5e-6):
  g=[]
  for i in range(len(v)):
   h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;g.append((fun(u)-fun(l))/(2*h*max(1,np.count_nonzero(~mask.all(1)))))
  scores.append(max(abs(np.asarray(g))))
 gaps=[]
 for sign in(-1.,1.):
  u=v+sign*1e-4*np.linspace(-1,1,len(v));gaps.append(abs(fun(u)-fun.direct(u)))
 rec=dict(preflight=bool(max(scores)<=1e-5 and identity<=1e-6 and max(gaps)<=1e-8),center=v.tolist(),score_per_person=float(max(scores)),likelihood_identity=identity,full_probability_identity=fun.pure_error,acceleration_identity=max(gaps),probability=fun.diagonal_probability.tolist(),full_coordinates=len(v),mask=mask.astype(int).tolist(),observed_cells=int((~mask).sum()),missing_cells=int(mask.sum()))
 if rec["preflight"]:
  H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;ev=np.linalg.eigvalsh(I);sc=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(sc[:,None]*sc[None,:])));rec.update(condition=float(ev[-1]/ev[0])if ev[0]>0 else None,information_stability=stability)
  rec["preflight"]=bool(ev[0]>0 and ev[-1]/ev[0]<=1e8 and stability<=.001)
  if rec["preflight"]:
   cov=np.linalg.inv(I);rec.update(covariance=cov.tolist(),SE=np.sqrt(np.diag(cov)).tolist())
 return rec
