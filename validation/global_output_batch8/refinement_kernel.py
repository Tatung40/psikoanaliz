"""Explicit bounded marginal-ML continuation; fixed public EM endpoint, no EM."""
import time
import numpy as np
from mirt.results.fit_result import FitResult
from validation.global_output_batch7.joint_kernel import specification,joint_function,hessian,apply_parameters,covariance
def candidate(outcome):
 started=time.perf_counter();diag=dict(applied=False,termination="REFUSED",iterations=0,evaluations=0,max_iterations=3,max_backtracking=8,max_seconds=10.,new_item_calibration_campaigns=0)
 original=outcome["fit"]
 def finish(out,status):
  diag.update(termination=status,seconds=time.perf_counter()-started)
  return out,diag
 try:
  from core.irt_mirt_3d_information import enrich
  pre=enrich(outcome,dict(metadata={},tables={}))
  if "Joint_parameter_SD"in pre["tables"]:return finish(outcome,"ALREADY_STATIONARY")
  md=pre["metadata"];initial=md.get("Joint_information_score_per_person")
  if md.get("Joint_information_refusal")!="Full joint stationarity/likelihood gate failed"or initial is None or not 1e-5<initial<=1e-4 or md["Joint_information_likelihood_identity"]>1e-6:return finish(outcome,"INELIGIBLE_ENDPOINT")
  if outcome["model"]!="2PL":return finish(outcome,"INELIGIBLE_MODEL")
  fit=FitResult.from_dict(original.to_dict(include_standard_errors=False));model=fit.model;p=np.asarray(outcome["pattern"],bool);x=outcome["coded"].to_numpy(int);S=np.asarray(outcome["covariance"])
  blocks,_=specification("2PL",model,p);v=np.r_[blocks.ravel(),S[[0,0,1],[1,2,2]]];raw=v.copy()
  z,w=np.polynomial.hermite.hermgauss(15);z*=np.sqrt(2);w/=np.sqrt(np.pi);mesh=np.meshgrid(z,z,z,indexing="ij");nodes=np.column_stack([a.ravel()for a in mesh]);weights=np.einsum("i,j,k->ijk",w,w,w).ravel()
  base=joint_function(model,"2PL",x,p,nodes,weights,v)
  def fun(u):
   if time.perf_counter()-started>10:raise TimeoutError("Prospective 10-second continuation bound")
   diag["evaluations"]+=1;return base(u)
  def gradients(u):
   gs=[]
   for step in(1e-5,5e-6):
    g=[]
    for i in range(len(u)):
     h=step*max(1,abs(u[i]));a=u.copy();b=u.copy();a[i]+=h;b[i]-=h;g.append((fun(a)-fun(b))/(2*h))
    gs.append(np.asarray(g))
   return gs
  def information(u):
   H1=hessian(fun,u,.01);H2=hessian(fun,u,.005);I=-(4*H2-H1)/3
   ev=np.linalg.eigvalsh(I);scale=np.sqrt(abs(np.diag(I)));stability=float(np.max(abs(H1-H2)/(scale[:,None]*scale[None,:])))
   if ev[0]<=0 or ev[-1]/ev[0]>1e8 or stability>.001:raise ValueError("Original full information gate failed")
   return I,float(ev[-1]/ev[0]),stability
  ll=fun(v);diag.update(raw_center=raw.tolist(),raw_logLik=float(original.log_likelihood),raw_computed_logLik=ll,raw_gradient_per_person=float(initial),steps=[])
  for iteration in range(3):
   gs=gradients(v);score=max(float(max(abs(g)))/len(x)for g in gs)
   if score<=1e-5:break
   I,cond,stability=information(v);delta=np.linalg.solve(I,gs[-1]);delta*=min(1.,.01/max(abs(delta)/np.maximum(abs(v),.1)))
   accepted=False
   for j in range(8):
    u=v+delta*2.**(-j);b=u[:-3].reshape(15,2)
    if np.any(b[:,0]<.1)or np.any(b[:,0]>5)or np.any(abs(b[:,1])>6):continue
    try:covariance(u[-3:]);newll=fun(u)
    except(ValueError,np.linalg.LinAlgError):continue
    if newll>=ll and newll>=original.log_likelihood:
     diag["steps"].append(dict(step=iteration+1,backtracking=j,logLik=newll,gradient_per_person=score,condition=cond,stability=stability))
     v=u;ll=newll;diag["iterations"]+=1;accepted=True;break
   if not accepted:return finish(outcome,"NO_NONDECREASING_VALID_STEP")
  gs=gradients(v);score=max(float(max(abs(g)))/len(x)for g in gs);I,cond,stability=information(v);cov=np.linalg.inv(I)
  diag.update(candidate_center=v.tolist(),candidate_logLik=ll,candidate_gradient_per_person=score,condition=cond,information_stability=stability,likelihood_gain=ll-original.log_likelihood)
  if score>1e-5 or ll<original.log_likelihood:return finish(outcome,"ORIGINAL_FINAL_GATE_FAILED")
  apply_parameters(model,"2PL",p,v);fit.latent_covariance=covariance(v[-3:]);fit.latent_mean=np.zeros(3);fit.log_likelihood=ll
  fit.aic=2*fit.n_parameters-2*ll;fit.bic=np.log(len(x))*fit.n_parameters-2*ll
  refined=dict(outcome,fit=fit,covariance=fit.latent_covariance)
  # The returned object is clone-only; caller retains the genuine raw EM parent.
  diag.update(applied=True,full_covariance=cov.tolist(),SE=np.sqrt(np.diag(cov)).tolist(),likelihood_identity=abs(base(v)-ll),full_probability_identity=base.pure_error)
  return finish(refined,"STATIONARY_NONDECREASING")
 except(TimeoutError,ValueError,TypeError,AttributeError,KeyError,np.linalg.LinAlgError)as e:
  diag["error"]=type(e).__name__+": "+str(e);return finish(outcome,"BOUNDED_REFUSAL")
