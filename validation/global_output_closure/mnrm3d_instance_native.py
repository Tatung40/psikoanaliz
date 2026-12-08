"""MNRM3D_PARTIAL_NEW_INSTANCE_V1: new prospectively registered N1050 instance; mechanism unchanged."""
import hashlib,json,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from mirt.results.fit_result import FitResult
from validation.mega_scientific_closure_ii.joint_kernel import specification,joint_function,hessian,apply_parameters,covariance
from validation.global_output_closure.mnrm3d_instance_kernel import objective
OUT=Path("validation-output/mnrm3d_instance");OUT.mkdir(parents=True,exist_ok=True)
def default(v):
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,np.ndarray):return v.tolist()
 raise TypeError(type(v).__name__)
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2,default=default,allow_nan=False)+"\n")
def run():
 start=time.process_time();archive=json.loads(Path("validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"]
 paths={"settings.json":"settings.json","integration.csv":"integration.csv","Python/metadata.json":"original_metadata.json","Python/fit.json":"original_fit.json","data.csv":"original_data.csv"}
 for src,dst in paths.items():(OUT/dst).write_text(archive["NRM/"+src])
 save("SOURCE_HASHES.json",{src:hashlib.sha256(archive["NRM/"+src].encode()).hexdigest()for src in paths})
 cfg=json.loads((OUT/"settings.json").read_text());payload=json.loads((OUT/"original_fit.json").read_text());fit=FitResult.from_dict(payload);m=fit.model;old_complete_LL=float(fit.log_likelihood)
 N=1050;p=np.asarray(cfg["pattern"],bool);cols=list(pd.read_csv(OUT/"original_data.csv").columns)
 assert fit.converged and fit.n_parameters==75 and len(cols)==12
 assert np.array_equal(p,np.repeat(np.eye(3,dtype=bool),4,axis=0))
 St=np.asarray(payload["latent_covariance"]);rng=np.random.default_rng(np.random.SeedSequence([20261209,9301,0]))
 theta=rng.multivariate_normal(np.zeros(3),St,size=N);P=np.asarray(m.probability(theta),float);assert P.shape==(N,12,4)
 x=pd.DataFrame((rng.random((N,12,1))>np.cumsum(P,2)).sum(2),columns=cols);x.to_csv(OUT/"complete_generated.csv",index=False)
 save("GENERATION.json",dict(N=N,seed=[20261209,9301,0],response_sha256=hashlib.sha256(x.to_numpy().tobytes()).hexdigest(),truth="archived complete fit"))
 mask=np.zeros(x.shape,bool);mask[np.arange(N),np.arange(N)%12]=True
 partial=x.mask(mask);partial.to_csv(OUT/"data.csv",index=False);coded=partial.fillna(-1).to_numpy(int)
 assert all(set(partial[c].dropna())==set(range(4))for c in partial)
 S=np.asarray(payload["latent_covariance"]);assert np.array_equal(np.diag(S),np.ones(3))
 assert payload.get("latent_mean")is None or np.array_equal(np.asarray(payload["latent_mean"]),np.zeros(3))
 blocks,C=specification("NRM",m,p);v0=np.r_[blocks.ravel(),S[[0,0,1],[1,2,2]]]
 grid=pd.read_csv(OUT/"integration.csv");nodes=grid.iloc[:,:3].to_numpy();w=grid.weight.to_numpy()
 evaluate=objective(m,coded,p,nodes,w);f0,g0=evaluate(v0)
 fun0=joint_function(m,"NRM",coded,p,nodes,w,v0)
 numeric=[]
 for i in range(75):
  h=1e-5*max(1,abs(v0[i]));u=v0.copy();l=v0.copy();u[i]+=h;l[i]-=h;numeric.append((fun0(u)-fun0(l))/(2*h))
 gradient_gap=float(np.max(abs(g0-numeric)));identity=abs(f0-fun0(v0))
 save("ANALYTIC_SCORE_PREFLIGHT.json",dict(max_gap=gradient_gap,objective_identity=identity,initial_score_per_person=max(abs(g0))/N))
 assert gradient_gap<=1e-4 and identity<=1e-8
 # Exact unconstrained Cholesky-correlation computational coordinates.
 # Physical item bounds, unit variances, three correlations and ML remain unchanged.
 def encode(r):
  L=np.linalg.cholesky(covariance(r));L=L/np.diag(L)[:,None]
  return L[[1,2,2],[0,0,1]]
 def decode(e):
  a,b,c=e;A=np.sqrt(1+a*a);D=np.sqrt(1+b*b+c*c);t=a*b+c
  r=np.array([a/A,b/D,t/(A*D)])
  T=np.array([[A**-3,0,0],[0,(1+c*c)/D**3,-b*c/D**3],
   [b/(A*D)-t*a/(A**3*D),a/(A*D)-t*b/(A*D**3),1/(A*D)-t*c/(A*D**3)]])
  return r,T
 e0=encode(v0[-3:]);r0,T0=decode(e0);numerical_T=np.empty((3,3))
 for i in range(3):
  u=e0.copy();l=e0.copy();u[i]+=1e-5;l[i]-=1e-5;numerical_T[:,i]=(decode(u)[0]-decode(l)[0])/2e-5
 transform_gap=float(np.max(abs(T0-numerical_T)))
 assert max(abs(r0-v0[-3:]))<=1e-12 and transform_gap<=1e-8
 bounds=[(-5,5),(-5,5),(-5,5),(-6,6),(-6,6),(-6,6)]*12+[(None,None)]*3
 optimizer_start=time.process_time()
 def target(u):
  if time.process_time()-optimizer_start>900:raise TimeoutError("Prospective 900 CPU second continuation limit")
  try:
   rho,T=decode(u[-3:]);v=np.r_[u[:72],rho];value,gradient=evaluate(v)
   gradient=np.r_[gradient[:72],gradient[-3:]@T]
   if not np.isfinite(value)or not np.isfinite(gradient).all():raise ValueError("Invalid objective")
   return -value,-gradient
  except np.linalg.LinAlgError:return 1e100,np.zeros(75)
  except ValueError:return 1e100,np.zeros(75)
 opt=minimize(target,np.r_[v0[:72],e0],jac=True,method="L-BFGS-B",bounds=bounds,options=dict(maxiter=200,ftol=1e-12,gtol=1e-6,maxls=30))
 v=np.r_[opt.x[:72],decode(opt.x[-3:])[0]];ll,grad=evaluate(v);S=covariance(v[-3:])
 save("NATIVE_OPTIM_RAW.json",dict(success=bool(opt.success),message=str(opt.message),iterations=int(opt.nit),evaluations=int(opt.nfev),center=v,initial_logLik=f0,logLik=ll,likelihood_gain=ll-f0,score_per_person=float(max(abs(grad))/N),new_masked_item_calibrations=1,original_complete_fit_reused=False,start="data-generating truth",original_complete_iterations=fit.n_iterations,computational_rho_Jacobian_gap=transform_gap))
 assert opt.success and ll>=f0 and max(abs(grad))/N<=1e-5
 assert np.all(abs(v.reshape(-1)[:72].reshape(12,6)[:,:3])<4.9999)and np.all(abs(v[:72].reshape(12,6)[:,3:])<5.9999)
 apply_parameters(m,"NRM",p,v)
 fit.latent_covariance=S;fit.log_likelihood=ll;fit.n_iterations=int(opt.nit);fit.converged=True
 save("NEW_MASKED_FIT.json",fit.to_dict(include_standard_errors=False))
 save("metadata.json",dict(logLik=ll,common_logLik=ll,converged=True,calibration="One observed-data joint ML optimization from the data-generating truth (new N1050 instance)",original_complete_fit_logLik=old_complete_LL))
 fun=joint_function(m,"NRM",coded,p,nodes,w,v);acc=[]
 for sign in(-1,1):
  u=v+sign*1e-4*np.linspace(-1,1,75);acc.append(abs(fun(u)-fun.direct(u)))
 for pair in((0,24),(0,72),(72,73)):
  for sign in(-1,1):
   u=v.copy();u[list(pair)]+=sign*1e-4;acc.append(abs(fun(u)-fun.direct(u)))
 scores=[]
 for step in(1e-5,5e-6):
  g=[]
  for i in range(75):
   h=step*max(1,abs(v[i]));u=v.copy();l=v.copy();u[i]+=h;l[i]-=h;g.append((fun(u)-fun(l))/(2*h*N))
  scores.append(max(abs(np.asarray(g))))
 rec=dict(preflight=bool(max(scores)<=1e-5 and max(acc)<=1e-8 and abs(fun(v)-ll)<=1e-6),center=v,full_coordinates=75,score_per_person=max(scores),likelihood_identity=abs(fun(v)-ll),acceleration_identity=max(acc),full_probability_identity=fun.pure_error,probability=fun.diagonal_probability,new_masked_item_calibrations=1,Monte_Carlo=0)
 save("Python_preflight.json",rec);assert rec["preflight"]
 H1=hessian(fun,v,.01);H2=hessian(fun,v,.005);I=-(4*H2-H1)/3;ev=np.linalg.eigvalsh(I);scale=np.sqrt(abs(np.diag(I)));stable=float(np.max(abs(H1-H2)/(scale[:,None]*scale[None,:])))
 rec.update(information=I,condition=float(ev[-1]/ev[0])if ev[0]>0 else None,information_stability=stable)
 rec["preflight"]=bool(ev[0]>0 and ev[-1]/ev[0]<=1e8 and stable<=.001)
 if rec["preflight"]:
  V=np.linalg.inv(I);rec.update(covariance=V,SE=np.sqrt(np.diag(V)))
 save("Python.json",rec)
 return rec["preflight"]
if __name__=="__main__":
 try:passed=run()
 except Exception:
  passed=False;save("Python.json",dict(preflight=False,error=traceback.format_exc(),Monte_Carlo=0))
 print("MNRM3D_INSTANCE_NATIVE="+json.dumps(dict(passed=bool(passed))),flush=True)
