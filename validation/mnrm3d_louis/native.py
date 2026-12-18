"""Evaluate one frozen center in its exact alternative nominal chart; no fit."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from mirt.results.fit_result import FitResult
from validation.global_output_closure.mnrm3d_instance_kernel import objective
from validation.mega_scientific_closure_ii.joint_kernel import apply_parameters,joint_function,probability
from validation.mnrm3d_louis.louis import information

OUT=Path("validation-output/mnrm3d_louis")
OUT.mkdir(parents=True,exist_ok=True)
P=json.loads(Path("validation/mnrm3d_louis/PROTOCOL.json").read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def save(n,v): (OUT/n).write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+"\n")
def chart():
 t=np.array([[0.,0.,-1.],[1.,0.,-1.],[0.,1.,-1.]])
 B=np.eye(75)
 for i in range(24):B[3*i:3*i+3,3*i:3*i+3]=t
 assert np.array_equal(np.linalg.inv(B)@B,np.eye(75))
 return B
def run():
 gen=Path("previous/GENERATION.json").read_bytes()
 point=Path("failed/validation-output/mnrm3d_instance/RECOVERED_POINT_RAW.json").read_bytes()
 assert sha(gen)==P["data_source"]["generation_sha256"] and sha(point)==P["point_source"]["point_sha256"]
 gen=json.loads(gen);raw=json.loads(point)
 old=np.asarray(raw["center"],float);assert old.shape==(75,) and raw["score_per_person"]<=1e-5
 archive=json.loads(Path("validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"]
 for k,h in P["source_hashes"].items():assert sha(archive["NRM/"+k].encode())==h
 fit=FitResult.from_dict(json.loads(archive["NRM/Python/fit.json"]))
 cfg=json.loads(archive["NRM/settings.json"]);pat=np.asarray(cfg["pattern"],bool)
 assert np.array_equal(pat,np.repeat(np.eye(3,dtype=bool),4,axis=0))
 rng=np.random.default_rng(np.random.SeedSequence(gen["seed"]));N=gen["N"];assert N==1050
 theta=rng.multivariate_normal(np.zeros(3),np.asarray(fit.latent_covariance),size=N)
 probs=probability(fit.model,theta);x=(rng.random((N,12,1))>np.cumsum(probs,2)).sum(2)
 assert sha(x.tobytes())==gen["response_sha256"]==P["data_source"]["response_sha256"]
 x[np.arange(N),np.arange(N)%12]=-1
 (OUT/"integration.csv").write_text(archive["NRM/integration.csv"])
 grid=pd.read_csv(OUT/"integration.csv");nodes=grid.iloc[:,:3].to_numpy();w=grid.weight.to_numpy()
 B=chart();v=B@old;perm=np.array(P["reference_category_order"]);use=x>=0
 xx=x.copy();xx[use]=np.argsort(perm)[x[use]]
 assert np.array_equal(xx<0,x<0) and all(set(xx[:,j][xx[:,j]>=0])==set(range(4)) for j in range(12))
 old_ll,old_g=objective(fit.model,x,pat,nodes,w)(old)
 apply_parameters(fit.model,"NRM",pat,old);pold=probability(fit.model,nodes)
 new_ll,new_g=objective(fit.model,xx,pat,nodes,w)(v)
 apply_parameters(fit.model,"NRM",pat,v);pnew=probability(fit.model,nodes)
 probability_gap=float(np.max(abs(pnew-pold[:,:,perm])))
 score_gap=float(np.max(abs(new_g-np.linalg.solve(B.T,old_g))))
 score0=float(max(abs(old_g))/N);score1=float(max(abs(new_g))/N)
 max_slope=float(np.max(abs(v[:72].reshape(12,6)[:,:3])));max_intercept=float(np.max(abs(v[:72].reshape(12,6)[:,3:])))
 checks=dict(archived_LL_gap=abs(old_ll-raw["logLik"]),likelihood_gap=abs(new_ll-old_ll),probability_gap=probability_gap,transformed_score_gap=score_gap,old_score=score0,new_score=score1,max_slope=max_slope,max_intercept=max_intercept,old_max_slope=float(np.max(abs(old[:72].reshape(12,6)[:,:3]))),generation_sha256=gen["response_sha256"],new_calibrations=0,Monte_Carlo=0)
 save("CHART_DIAGNOSTICS.json",checks)
 assert checks["archived_LL_gap"]<=1e-6 and checks["likelihood_gap"]<=1e-6 and probability_gap<=1e-10 and score_gap<=1e-8
 assert max(score0,score1)<=1e-5 and max_slope<4.9999 and max_intercept<5.9999 and checks["old_max_slope"]>=4.9999
 cfg["category_labels"]=[cfg["category_labels"][i] for i in perm];save("settings.json",cfg)
 names=json.loads(archive["NRM/Python/fit.json"])["model"]["item_names"]
 pd.DataFrame(np.where(xx<0,np.nan,xx),columns=names).to_csv(OUT/"data.csv",index=False)
 fun=joint_function(fit.model,"NRM",xx,pat,nodes,w,v)
 identity=abs(fun(v)-new_ll);acc=0.
 for sign in (-1,1):
  u=v+sign*1e-4*np.linspace(-1,1,75);acc=max(acc,abs(fun(u)-fun.direct(u)))
 for pair in ((0,24),(0,72),(72,73)):
  for sign in (-1,1):
   u=v.copy();u[list(pair)]+=sign*1e-4;acc=max(acc,abs(fun(u)-fun.direct(u)))
 assert identity<=1e-6 and acc<=1e-8 and fun.pure_error<=1e-10
 scores=[]
 for step in (1e-5,5e-6):
  g=[]
  for j in range(75):
   h=step*max(1,abs(v[j]));u=v.copy();l=v.copy();u[j]+=h;l[j]-=h
   g.append((fun(u)-fun(l))/(2*h*N))
  scores.append(max(abs(np.asarray(g))))
 assert max(scores)<=1e-5
 # Exact Louis estimator; numerical Jacobians are independent guards, not the estimator.
 l0,g0,I0=information(old,x,nodes,w);l1,g1,I=information(v,xx,nodes,w)
 assert max(abs(l0-old_ll),abs(l1-new_ll))<=1e-6
 assert max(np.max(abs(g0-old_g)),np.max(abs(g1-new_g)))<=1e-4
 def normalized(A,M):
  sd=np.sqrt(abs(np.diag(M)));assert np.all(sd>0)
  return float(np.max(abs(A)/np.outer(sd,sd)))
 congruence=normalized(I0-B.T@I@B,I0)
 assert congruence<=1e-8
 def jacobian(step):
  evaluate=objective(fit.model,xx,pat,nodes,w)
  H=np.empty((75,75))
  for i in range(75):
   h=step*max(abs(v[i]),.1);u=v.copy();l=v.copy();u[i]+=h;l[i]-=h
   H[:,i]=(evaluate(u)[1]-evaluate(l)[1])/(2*h)
  assert normalized(H-H.T,I)<=.001
  return (H+H.T)/2
 H1=jacobian(1e-4);H2=jacobian(5e-5)
 oldH1=B.T@H1@B;oldH2=B.T@H2@B
 def check(M,A,C):
  ev=np.linalg.eigvalsh(M);assert ev[0]>0
  cond=float(ev[-1]/ev[0]);stable=normalized(A-C,M)
  exact=max(normalized(A+M,M),normalized(C+M,M))
  return dict(condition=cond,stability=stable,analytic_vs_jacobian=exact,min_eigenvalue=float(ev[0]))
 n=check(I,H1,H2);o=check(I0,oldH1,oldH2)
 save("INFORMATION_RAW.json",dict(H1=H1,H2=H2,information=I,original_information=I0))
 save("LOUIS_DIAGNOSTICS.json",dict(new_chart=n,original_chart=o,congruence=congruence,score_gap=float(max(np.max(abs(g0-old_g)),np.max(abs(g1-new_g)))),likelihood_gap=float(max(abs(l0-old_ll),abs(l1-new_ll)))))
 for record in (n,o):
  assert record["condition"]<=1e8 and record["stability"]<=.001 and record["analytic_vs_jacobian"]<=.001
 cond,stable=n["condition"],n["stability"];oldcond,oldstable=o["condition"],o["stability"]
 V=np.linalg.inv(I)
 save("metadata.json",dict(logLik=new_ll,common_logLik=new_ll,converged=True))
 save("Python.json",dict(preflight=True,center=v,original_center=old,information=I,covariance=V,SE=np.sqrt(np.diag(V)),full_coordinates=75,score_per_person=max(scores+[score0,score1]),condition=cond,information_stability=stable,original_condition=oldcond,original_information_stability=oldstable,likelihood_identity=identity,acceleration_identity=acc,full_probability_identity=fun.pure_error,probability=fun.diagonal_probability,new_item_calibrations=0,Monte_Carlo=0))
if __name__=="__main__":
 try:run()
 except Exception as e:
  save("Python.json",dict(preflight=False,error=repr(e),new_item_calibrations=0,Monte_Carlo=0));raise
