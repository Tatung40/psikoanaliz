"""One registered observed-ML continuation of an existing GPCM endpoint; no EM restart."""
import copy,time
from importlib.metadata import version
from mirt.models.polytomous import GeneralizedPartialCredit
import numpy as np
from scipy.optimize import minimize
from mirt.results.fit_result import FitResult
from mirt.estimation.base import _parameter_bounds
from validation.mega_scientific_closure.univariate_kernel import vector,function,apply

def refine(fit,responses):
 x=np.asarray(responses,float)
 if version("mirt")!="1.2.0"or type(fit.model)is not GeneralizedPartialCredit or x.shape!=(500,8)or not np.isnan(x).any()or fit.model.model_name!="GPCM"or fit.model.n_factors!=1 or fit.n_parameters!=32 or not np.all(np.asarray(fit.model.n_categories)==4):
  raise ValueError("Ortak GPCM iyileştirmesi yalnız kayıtlı N500/J8/C4 eksik-yanıt ML profilinde kullanılabilir.")
 if not all(np.asarray(fit.model.free_parameter_masks[k],bool).all()for k in("discrimination","steps")):raise ValueError("Tam serbest GPCM madde maskesi gerekli.")
 for field,target in (("latent_mean",[0.]),("latent_covariance",[[1.]])):
  val=getattr(fit,field,None)
  if val is not None and not np.array_equal(np.asarray(val),target):raise ValueError("Kayıtlı GPCM ölçeği N(0,1).")
 m=copy.deepcopy(fit.model)
 if tuple(_parameter_bounds(m,"discrimination"))!=(.1,5.)or tuple(_parameter_bounds(m,"steps"))!=(-6.,6.):raise ValueError("Orijinal madde sınırları uyuşmuyor.")
 cfg=dict(case="GPCM",J=8,N=500,n_categories=4,fixed=False,common=False,estimation="ML")
 z,w=np.polynomial.hermite.hermgauss(61);fun=function(cfg,m,x,z*np.sqrt(2),w/np.sqrt(np.pi));v=vector(cfg,m.parameters);before=fun(v)
 if abs(before-fit.log_likelihood)>1e-6:raise ValueError("Ortak gözlenen olabilirlik başlangıç kestirimini yeniden üretmedi.")
 def score(t):
  checks=[]
  for step in(1e-5,5e-6):
   g=[]
   for j in range(len(t)):
    h=step*max(1,abs(t[j]));a=t.copy();b=t.copy();a[j]+=h;b[j]-=h;g.append((fun(a)-fun(b))/(2*h*len(x)))
   checks.append(max(abs(np.asarray(g))))
  return float(max(checks))
 initial_score=score(v)
 if fit.converged and initial_score<=1e-5:
  return fit,dict(accepted=False,reason="Yakınsama/durağanlık geçti; ek madde optimizasyonu yapılmadı.",score_per_person=initial_score,optimizer_calls=0)
 start=time.monotonic();cpu=time.process_time();last=[before]
 def objective(t):
  if time.monotonic()-start>120:raise TimeoutError("Kayıtlı120s ortak ML iyileştirme sınırı aşıldı.")
  return -fun(t)
 def callback(t):
  value=fun(t)
  if value<last[0]-1e-10:raise ValueError("Ortak ML olabilirliği azaldı; yeni nokta reddedildi.")
  last[0]=value
 bounds=[b for j in range(8)for b in[(.1,5.)]+[(-6.,6.)]*3]
 opt=minimize(objective,v,jac="3-point",method="L-BFGS-B",bounds=bounds,callback=callback,options=dict(maxiter=200,ftol=1e-12,gtol=1e-8,maxls=30))
 value=fun(opt.x);residual=score(opt.x)
 if not opt.success or value<before-1e-10 or residual>1e-5 or not np.isfinite(opt.x).all():raise ValueError("Ortak ML yakınsama/olabilirlik/durağanlık kapısı geçmedi; yeni sonuç gösterilmez.")
 apply(cfg,m,opt.x);m._is_fitted=True;out=FitResult.from_dict(fit.to_dict(include_standard_errors=False));out.model=m
 out.log_likelihood=float(value);out.converged=True;out.n_iterations=int(fit.n_iterations)+int(opt.nit)
 out.aic=-2*value+2*out.n_parameters;out.bic=-2*value+np.log(out.n_observations)*out.n_parameters
 trace=dict(accepted=True,path="Aynı gözlenen ML: arşivlenmiş EM son noktasından sınırlı ortak iyileştirme",original_EM_converged=bool(fit.converged),original_EM_iterations=int(fit.n_iterations),iterations=int(opt.nit),max_iter=200,max_seconds=120,logLik_gain=float(value-before),score_per_person=residual,optimizer_calls=1,CPU_seconds=time.process_time()-cpu)
 return out,trace
