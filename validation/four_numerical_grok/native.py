"""One safeguarded Newton/trust-region recovery, physical75 coordinates, no item box."""
import json,time,traceback
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from validation.global_output_closure.mnrm3d_instance_kernel import objective
from validation.mega_scientific_closure_ii.joint_kernel import joint_function,hessian,apply_parameters,covariance
ROOT=Path.cwd();OUT=ROOT/"validation-output/mnrm3d_instance";OUT.mkdir(parents=True,exist_ok=True)
def save(name,obj):
 def convert(x):
  if isinstance(x,np.ndarray):return x.tolist()
  if isinstance(x,np.generic):return x.item()
  raise TypeError(type(x).__name__)
 (OUT/name).write_text(json.dumps(obj,indent=2,default=convert,allow_nan=False)+"\n")
def run():
 started=time.process_time()
 # Execute only the unchanged deterministic preparation prefix, never old fitting code.
 src=(ROOT/"validation/global_output_closure/mnrm3d_instance_native.py").read_text()
 marker=" evaluate=objective(m,coded,p,nodes,w);f0,g0=evaluate(v0)"
 assert src.count(marker)==1
 ns={"__name__":"_archived_preparation"}
 exec(compile(src.split(marker)[0]+" return m,coded,p,nodes,w,v0,cfg\n","<archived preparation only>","exec"),ns)
 model,coded,pattern,nodes,weights,truth,cfg=ns["run"]()
 old=ROOT/"validation-output/mnrm3d_previous"
 generation=json.loads((OUT/"GENERATION.json").read_text())
 assert generation==json.loads((old/"GENERATION.json").read_text()),"Archived N1050 generation identity failed"
 raw=json.loads((old/"NATIVE_OPTIM_RAW.json").read_text())
 center=np.asarray(raw["center"],float)
 assert center.shape==(75,)and raw["score_per_person"]>1e-5
 evaluate=objective(model,coded,pattern,nodes,weights)
 initial,gradient=evaluate(center)
 assert abs(initial-raw["logLik"])<=1e-6
 assert abs(max(abs(gradient))/1050-raw["score_per_person"])<=1e-8
 scale=np.maximum(abs(center),.1);u=np.zeros(75);radius=1.;history=[];evaluations=0
 def fg(z):
  nonlocal evaluations
  if time.process_time()-started>540:raise TimeoutError("Reserved native CPU budget exhausted; no retry")
  v=center+scale*z
  covariance(v[-3:])
  value,g=evaluate(v);evaluations+=1
  if not np.isfinite(value)or not np.isfinite(g).all():raise ValueError("Nonfinite actual objective/score")
  return -value,-scale*g
 def H(z):
  # Jacobian of independently archived analytic physical score, all cross-blocks.
  result=np.empty((75,75));step=1e-4
  for j in range(75):
   up=z.copy();dn=z.copy();up[j]+=step;dn[j]-=step
   result[:,j]=(fg(up)[1]-fg(dn)[1])/(2*step)
  if not np.isfinite(result).all():raise ValueError("Nonfinite full information")
  relative=np.max(abs(result-result.T))/max(1.,np.max(abs(result)))
  if relative>1e-4:raise ValueError("Full score Jacobian symmetry failed")
  return (result+result.T)/2
 value,g=fg(u)
 for iteration in range(20):
  physical_score=float(max(abs(g/scale))/1050)
  if physical_score<=1e-5:break
  information=H(u);e,V=np.linalg.eigh(information);proj=V.T@g
  # Solve the quadratic trust-region subproblem; regularization is step-only.
  shift=max(0.,-float(e[0])+1e-10*max(1.,max(abs(e))))
  def step(lam):return -(V@(proj/(e+lam)))
  if shift==0 and np.linalg.norm(step(0))<=radius:s=step(0)
  else:
   low=max(shift,np.finfo(float).eps);high=max(1.,low*2)
   while np.linalg.norm(step(high))>radius:high*=2
   if np.linalg.norm(step(low))<=radius:
    s=step(low)
    if shift>0:
     extra=np.sqrt(max(0.,radius*radius-float(s@s)))*V[:,0]
     choices=(s+extra,s-extra)
     s=min(choices,key=lambda d:float(g@d+.5*d@information@d))
   else:
    lam=brentq(lambda x:np.linalg.norm(step(x))-radius,low,high);s=step(lam)
  predicted=float(-g@s-.5*s@information@s)
  if not predicted>0:raise ValueError("No descent trust-region step")
  try:newvalue,newg=fg(u+s)
  except (ValueError,np.linalg.LinAlgError):newvalue=np.inf;newg=None
  ratio=(value-newvalue)/predicted
  accepted=bool(ratio>.1)
  history.append(dict(iteration=iteration,score_per_person=physical_score,radius=radius,ratio=float(ratio)if np.isfinite(ratio)else None,accepted=accepted,information_min_eigenvalue=float(e[0])))
  save("NEWTON_RAW.json",dict(history=history,evaluations=evaluations,CPU_seconds=time.process_time()-started,attempts=1,item_bounds_used=False))
  if ratio<.25:radius*=.25
  elif ratio>.75 and np.linalg.norm(s)>.9*radius:radius=min(2*radius,8.)
  if accepted:u+=s;value,g=newvalue,newg
  if radius<1e-10:raise ValueError("Trust-region stagnation")
 else:raise ValueError("Single recovery did not reach stationarity")
 v=center+scale*u;ll,score=evaluate(v)
 save("RECOVERED_POINT_RAW.json",dict(center=v,logLik=ll,score_per_person=float(max(abs(score))/1050),CPU_seconds=time.process_time()-started,item_bounds_used=False,attempts=1))
 assert ll>=initial and max(abs(score))/1050<=1e-5
 # Original scientific/production admission remains strict even with unboxed optimization.
 assert np.all(abs(v[:72].reshape(12,6)[:,:3])<4.9999),"Original slope-interior admission FAILED"
 assert np.all(abs(v[:72].reshape(12,6)[:,3:])<5.9999),"Original intercept-interior admission FAILED"
 apply_parameters(model,"NRM",pattern,v)
 fun=joint_function(model,"NRM",coded,pattern,nodes,weights,v)
 assert abs(fun(v)-ll)<=1e-6 and fun.pure_error<=1e-10
 acceleration=0.
 for pair in((0,24),(0,72),(72,73)):
  for sign in(-1,1):
   p=v.copy();p[list(pair)]+=sign*1e-4
   acceleration=max(acceleration,abs(fun(p)-fun.direct(p)))
 assert acceleration<=1e-8
 scores=[]
 for step in(1e-5,5e-6):
  grads=[]
  for j in range(75):
   h=step*max(1,abs(v[j]));up=v.copy();dn=v.copy();up[j]+=h;dn[j]-=h
   grads.append((fun(up)-fun(dn))/(2*h*1050))
  scores.append(max(abs(np.asarray(grads))))
 assert max(scores)<=1e-5
 H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3
 ev=np.linalg.eigvalsh(I);sc=np.sqrt(abs(np.diag(I)))
 stability=float(np.max(abs(H1-H2)/np.outer(sc,sc)))
 save("INFORMATION_RAW.json",dict(center=v,H1=H1,H2=H2,information=I,eigenvalues=ev,stability=stability))
 assert ev[0]>0 and ev[-1]/ev[0]<=1e8 and stability<=.001
 C=np.linalg.inv(I)
 save("metadata.json",dict(logLik=ll,common_logLik=ll,converged=True))
 save("Python.json",dict(preflight=True,center=v,information=I,covariance=C,SE=np.sqrt(np.diag(C)),full_coordinates=75,score_per_person=max(scores),condition=float(ev[-1]/ev[0]),information_stability=stability,likelihood_identity=abs(fun(v)-ll),acceleration_identity=acceleration,full_probability_identity=fun.pure_error,probability=fun.diagonal_probability,new_masked_item_calibrations=1,Monte_Carlo=0))
if __name__=="__main__":
 try:run()
 except Exception:
  save("Python.json",dict(preflight=False,error=traceback.format_exc(),attempts=1,Monte_Carlo=0))
  raise
