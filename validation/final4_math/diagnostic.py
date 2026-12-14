"""New fixed-point KKT geometry and efficient-score algebra. No optimizer or refit."""
import copy,hashlib,itertools,json,resource,time,traceback
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from mirt.results.fit_result import FitResult
from validation.global_output_closure.third_nominal_partial_kernel import objective
from validation.mega_scientific_closure_ii.joint_kernel import covariance
OUT=Path("validation-output/final4-math");OUT.mkdir(parents=True,exist_ok=True)
resource.setrlimit(resource.RLIMIT_CPU,(120,121))
START=time.process_time()
def save(n,d):
 (OUT/n).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.tolist()if isinstance(x,np.ndarray)else x.item())+"\n")
def diagnostic():
 files=list(Path("validation-input/final4").rglob("NATIVE_OPTIM_RAW.json"))
 assert len(files)==1,"exactly one original N350 raw point required"
 raw=json.loads(files[0].read_text());v=np.asarray(raw["center"],float)
 assert v.shape==(75,) and abs(raw["logLik"]+5202.3126800809105)<=1e-6
 archive=json.loads(Path("validation/mirt_cfa_phase2/EVIDENCE.json").read_text())["files"]
 fit=FitResult.from_dict(json.loads(archive["NRM/Python/fit.json"]))
 cfg=json.loads(archive["NRM/settings.json"])
 import io
 x=pd.read_csv(io.StringIO(archive["NRM/data.csv"])).to_numpy(float)
 x[np.arange(350),np.arange(350)%12]=np.nan
 coded=np.where(np.isnan(x),-1,x).astype(int)
 grid=pd.read_csv(io.StringIO(archive["NRM/integration.csv"]))
 z=grid.iloc[:,:3].to_numpy();w=grid.weight.to_numpy()
 fun=objective(copy.deepcopy(fit.model),coded,np.asarray(cfg["pattern"],bool),z,w)
 ll,g=fun(v);assert abs(ll-raw["logLik"])<=1e-6
 limit=np.r_[np.tile([5.,5.,5.,6.,6.,6.],12),[np.inf]*3]
 upper=v[:72]>=limit[:72]-1e-10;lower=v[:72]<=-limit[:72]+1e-10
 active=np.r_[upper|lower,[False]*3]
 projected=g.copy();projected[:72][upper]=np.minimum(g[:72][upper],0);projected[:72][lower]=np.maximum(g[:72][lower],0)
 numeric=[];Hs=[]
 for step in (1e-5,5e-6):
  H=np.empty((75,75));gg=[]
  for j in range(75):
   h=step*max(1,abs(v[j]));p=v.copy();m=v.copy();p[j]+=h;m[j]-=h
   fp,gp=fun(p);fm,gm=fun(m);gg.append((fp-fm)/(2*h));H[:,j]=(gp-gm)/(2*h)
  numeric.append(np.asarray(gg));Hs.append(H)
 gap=max(float(np.max(abs(q-g)))for q in numeric);assert gap<=1e-4
 H=(Hs[0]+Hs[0].T)/2
 scale=np.sqrt(np.maximum(abs(np.diag(H)),np.finfo(float).tiny))
 stability=float(np.max(abs(Hs[0]-Hs[1])/np.outer(scale,scale)))
 assert stability<=.001
 C=np.asarray(json.loads(Path("validation/mega_scientific_closure_ii/NOMINAL_INFORMATION.json").read_text())["models"]["NRM"]["Python"]["covariance"])
 L=np.linalg.cholesky(C);I=-H;Iw=L.T@I@L
 strict=active.copy()
 strict[:72]&=np.where(upper,g[:72]>350e-5,np.where(lower,g[:72]<-350e-5,False))
 critical=np.flatnonzero(~strict)
 ev=np.linalg.eigvalsh(H[np.ix_(critical,critical)])
 def spectrum(A):
  e=np.linalg.eigvalsh(A)
  return dict(min=float(e[0]),max=float(e[-1]),condition=float(e[-1]/e[0])if e[0]>0 else None)
 check=np.linspace(-1,1,75)*1e-7;f1=fun(v+L@check)[0]
 gu=L.T@g;prediction=ll+gu@check
 return dict(passed=True,loglik_identity=abs(ll-raw["logLik"]),analytic_gradient_gap=gap,score_jacobian_stability=stability,
  score_per_person=float(max(abs(g))/350),projected_score_per_person=float(max(abs(projected))/350),
  active_indices=np.flatnonzero(active),active_scores=g[active],critical_hessian_max_eigenvalue=float(ev[-1]),
  information=spectrum(I),affine_information=spectrum(Iw),affine_linearization_error=abs(f1-prediction),
  original_strict_interior_pass=bool(np.all(abs(v[:72])<limit[:72]-1e-4)),
  stationary_interior_elsewhere="UNDETERMINED: local derivatives do not prove global nonexistence",
  independent_R_partial_information_executed=False,optimizer_calls=0,new_fits=0,
  input_sha256=hashlib.sha256(files[0].read_bytes()).hexdigest())
def score_fixture():
 J,C=3,3
 a=np.array([[0.,.7,-.4],[0.,1.1,.3],[0.,-.6,.8]])
 d=np.array([[0.,.2,-.1],[0.,-.3,.4],[0.,.1,-.2]])
 q,w=np.polynomial.hermite.hermgauss(61);q*=np.sqrt(2);w/=np.sqrt(np.pi)
 rows=[]
 for mask in ((),(0,),(1,),(2,)):
  obs=[j for j in range(J)if j not in mask]
  for cats in itertools.product(range(C),repeat=len(obs)):
   y=np.full(J,-1,int);y[obs]=cats;rows.append(y)
 rows=np.asarray(rows);mask_weight=1/4
 def lane(a,d,delta,rows):
  logits=q[:,None,None]*a[None,:,:]+d[None,:,:]+(q*q-1)[:,None,None]*delta[None,:,:]
  logp=logits-logsumexp(logits,axis=2,keepdims=True);p=np.exp(logp)
  values=[];scores=[]
  for y in rows:
   lp=np.log(w).copy()
   for j in range(J):
    if y[j]>=0:lp+=logp[:,j,y[j]]
   z=logsumexp(lp);post=np.exp(lp-z);s=[]
   for j in range(J):
    diff=-p[:,j,1:].copy()
    if y[j]>=0:
     if y[j]>0:diff[:,y[j]-1]+=1
     s.extend(post@(diff*q[:,None]));s.extend(post@diff)
    else:s.extend([0.]*4)
   diff=-p[:,0,1:].copy()
   if y[0]>=0:
    if y[0]>0:diff[:,y[0]-1]+=1
    s.extend(post@(diff*(q*q-1)[:,None]))
   else:s.extend([0.,0.])
   values.append(float(z));scores.append(s)
  return np.asarray(values),np.asarray(scores)
 lp,G=lane(a,d,np.zeros_like(a),rows);prob=np.exp(lp)*mask_weight
 assert abs(prob.sum()-1)<1e-12 and max(abs(prob@G))<1e-12
 I=G.T@(prob[:,None]*G);assert np.linalg.eigvalsh(I)[0]>0
 Inn=I[:12,:12];Ind=I[:12,12:];S=I[12:,12:]-Ind.T@np.linalg.solve(Inn,Ind)
 residual=G[:,12]-G[:,:12]@np.linalg.solve(Inn,Ind[:,0])
 counts=1000*prob*(1+.1*residual/max(abs(residual)));assert min(counts)>0
 U=counts@G;ue=U[12:]-Ind.T@np.linalg.solve(Inn,U[:12])
 T=float(ue@np.linalg.solve(1000*S,ue))
 records=[]
 for perm in ([0,1,2],[2,0,1],[1,2,0]):
  perm=np.asarray(perm);ap=a[:,perm]-a[:,perm[0],None];dp=d[:,perm]-d[:,perm[0],None]
  yp=rows.copy();obs=yp>=0;yp[obs]=np.argsort(perm)[yp[obs]]
  lnew,Gnew=lane(ap,dp,np.zeros_like(a),yp)
  In=Gnew.T@(prob[:,None]*Gnew);Un=counts@Gnew
  Sn=In[12:,12:]-In[12:,:12]@np.linalg.solve(In[:12,:12],In[:12,12:])
  un=Un[12:]-In[12:,:12]@np.linalg.solve(In[:12,:12],Un[:12])
  tn=float(un@np.linalg.solve(1000*Sn,un))
  assert max(abs(lnew-lp))<=1e-10 and abs(tn-T)<=1e-8
  records.append(dict(permutation=perm,statistic=tn,absolute_gap=abs(tn-T)))
 # h=1 or theta is exactly an existing nuisance column: zero efficient information.
 for col in (0,2):
  v=I[:12,col];schur=I[col,col]-v@np.linalg.solve(Inn,v);assert abs(schur)<1e-12
 save("SCORE_INPUT.json",dict(a=a,d=d,nodes=q,weights=w,rows=rows,counts=counts,probability=prob,
  expected_scores=G,expected_information=I,expected_statistic=T))
 return dict(passed=True,category_rebasings=records,score_dimension=14,
  nuisance_rank=int(np.linalg.matrix_rank(Inn)),efficient_eigenvalues=np.linalg.eigvalsh(S),
  nuisance_score=float(max(abs(U[:12]))),statistic=T,synthetic_frequency_only=True,model_fits=0,
  not_original_cell_reference=True,original_alternative_not_specified=True)
results={"original_recovered_ids":[],"all_699_statuses_unchanged":True}
for name,fn in (("SCORE_ALGEBRA",score_fixture),("MNRM_KKT",diagnostic)):
 t=time.process_time()
 try:results[name]=fn()
 except Exception:results[name]={"passed":False,"error":traceback.format_exc()}
 results[name]["CPU_seconds"]=time.process_time()-t
 save("RAW.json",results)
results["total_CPU_seconds"]=time.process_time()-START;save("RAW.json",results)
print("FINAL4_MATH="+json.dumps(results,default=lambda x:x.tolist()if isinstance(x,np.ndarray)else x.item()),flush=True)
raise SystemExit(0 if all(results[k]["passed"]for k in ("MNRM_KKT","SCORE_ALGEBRA"))else 1)
