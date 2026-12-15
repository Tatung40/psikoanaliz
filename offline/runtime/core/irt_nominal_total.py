"""Fixed-item nominal score-distribution convolution for explicitly defined category scores."""
import numpy as np
from scipy.special import roots_hermitenorm,logsumexp
def validate(slopes,intercepts,weights,masks):
 a=np.asarray(slopes,float);b=np.asarray(intercepts,float);s=np.asarray(weights,float)
 if a.ndim!=2 or a.shape!=b.shape or a.shape!=s.shape or a.shape!=(8,4)or not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError("Doğrulanmış nominal puanlama NRM/J8/C4 katsayılarını gerektirir.")
 if not np.isfinite(s).all()or np.any(s!=np.floor(s))or s.min()<0 or s.max()>8 or np.any(np.ptp(s,axis=1)==0):raise ValueError("Her kategori için açık, değişken, negatif olmayan tam sayı puan ağırlıkları gerekir.")
 masks=sorted(set(map(int,masks)))
 if not masks or any(m<=0 or m>=256 for m in masks):raise ValueError("En az bir gözlenen madde gerekir.")
 return a,b,s.astype(int),masks
def grid(slopes,intercepts,weights,masks,n_quadpts=481):
 a,b,s,masks=validate(slopes,intercepts,weights,masks)
 if n_quadpts not in(241,481):raise ValueError("Doğrulanmış integrasyon düzeyi dışında.")
 theta,w=roots_hermitenorm(n_quadpts);w/=np.sqrt(2*np.pi)
 logits=theta[:,None,None]*a[None,:,:]+b[None,:,:];p=np.exp(logits-logsumexp(logits,axis=2,keepdims=True))
 cache={0:np.ones((n_quadpts,1))}
 def law(mask):
  if mask not in cache:
   bit=mask&-mask;j=bit.bit_length()-1;prev=law(mask^bit)
   out=np.zeros((n_quadpts,prev.shape[1]+int(s[j].max())))
   for k in range(4):out[:,s[j,k]:s[j,k]+prev.shape[1]]+=prev*p[:,j,k,None]
   cache[mask]=out
  return cache[mask]
 out={}
 for mask in masks:
  d=law(mask);mass=w@d;keep=mass>0
  totals=np.flatnonzero(keep);mean=(w*theta)@d[:,keep]/mass[keep]
  var=(w*theta**2)@d[:,keep]/mass[keep]-mean**2
  if not np.isfinite(mean).all()or not np.all(var>0):raise ValueError("Posterior integrasyon doğrulanamadı.")
  out[mask]=dict(totals=totals,theta=mean,SD=np.sqrt(var),mass=mass[keep])
 return out

from pathlib import Path
import hashlib,json,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/global_output_closure/MASTER_SECOND_NRM_TOTAL_EVIDENCE.json","validation/global_output_closure/MASTER_SECOND_NRM_ITEM_POINT.json","validation/global_output_closure/MASTER_SECOND_NRM_KERNEL_LOCK.json")
WARNING="Açık kategori puanlarıyla gözlenen toplam puana koşullu EAP ve posterior SS; örüntü EAP, örnekleme SH veya güven aralığı değildir. Maddelerin bilindiği varsayımına koşulludur."
def fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),*(ROOT/x for x in ASSETS)))
def available():
 from importlib.metadata import version
 try:
  p=json.loads((ROOT/ASSETS[0]).read_text());lock=json.loads((ROOT/ASSETS[2]).read_text())
  if hashlib.sha256(Path(__file__).read_bytes().split(b"\nfrom pathlib import Path")[0]).hexdigest()!=lock["sha256"]:return False
  return bool(version("mirt")=="1.2.0"and p["passed"]and p["comparison"]["passed"]and all(p["comparison"]["gates"].values()))
 except(OSError,ValueError,KeyError):return False
def archived_point(item_parameters=None):
 from mirt.results.fit_result import FitResult
 from core.irt_python_mirt_adapter import PythonMirtResult
 if not available():raise ValueError("Nominal ağırlıklı toplamın bağımsız R kanıtı yok.")
 fit=json.loads((ROOT/ASSETS[1]).read_text())["fit"]
 if item_parameters is not None and(set(item_parameters)!=set(fit["parameters"])or any(not np.array_equal(np.asarray(item_parameters[k]),v)for k,v in fit["parameters"].items())):raise ValueError("Arşiv nominal madde katsayıları değişti.")
 return PythonMirtResult("python_mirt","NRM",500,8,4,FitResult.from_dict(fit),estimation="ML",solver_settings=dict(max_iter=1000,tol=1e-8,n_quadpts=61))
def person_scores(outcome,responses,*,score_weights,identifiers=None):
 fit=outcome.fit
 if not available()or outcome.model!="NRM"or outcome.estimation!="ML"or(outcome.n_persons,outcome.n_items,outcome.n_categories)!=(500,8,4)or outcome.solver_settings!=dict(max_iter=1000,tol=1e-8,n_quadpts=61)or not fit.converged or fit.model.n_factors!=1:raise ValueError("Ağırlıklı nominal toplamın doğrulanmış N500/J8/C4/ML profili dışında.")
 for name,target in(("latent_mean",[0.]),("latent_covariance",[[1.]])):
  val=getattr(fit,name,None)
  if val is not None and not np.array_equal(val,target):raise ValueError("Doğrulanmış nominal posterior ölçeği N(0,1).")
 a=fit.model.parameters["slopes"];b=fit.model.parameters["intercepts"]
 x=np.asarray(responses,float);s=np.asarray(score_weights,float)
 if x.ndim!=2 or x.shape[1]!=8 or not len(x)or np.isinf(x).any()or(np.isfinite(x)&((x<0)|(x>3)|(x!=np.floor(x)))).any():raise ValueError("Geçerli nominal kategori kodları veya NaN gerekli.")
 if s.shape!=(8,4)or not np.array_equal(np.sort(s,axis=1),np.tile([0,1,3,4],(8,1))):raise ValueError("Doğrulanan açık puan ağırlıkları her maddede 0,1,3,4 değerlerinin bir permütasyonudur; otomatik sıra puanı atanmaz.")
 ids=pd.Series(list(identifiers)if identifiers is not None else range(1,len(x)+1))
 if len(ids)!=len(x)or ids.isna().any()or ids.duplicated().any():raise ValueError("Kimlikler benzersiz ve satırlarla eşleşmeli.")
 masks=np.isfinite(x)@(2**np.arange(8));requested=sorted(set(masks[masks>0].tolist()))
 theta=np.full(len(x),np.nan);sd=theta.copy();totals=theta.copy();status=np.full(len(x),"Yanıt yok; puan bastırıldı",object)
 if requested:
  fine=grid(a,b,s,requested,481);coarse=grid(a,b,s,requested,241)
  for mask in requested:
   q=fine[mask];old=coarse[mask];stable=np.maximum(abs(q["theta"]-old["theta"]),abs(q["SD"]-old["SD"]))<=1e-6;lookup={int(t):i for i,t in enumerate(q["totals"])}
   for n in np.flatnonzero(masks==mask):
    obs=np.flatnonzero(np.isfinite(x[n]));total=int(s[obs,x[n,obs].astype(int)].sum());i=lookup.get(total);totals[n]=total
    if i is not None and stable[i]:theta[n]=q["theta"][i];sd[n]=q["SD"][i];status[n]="Hesaplandı; maddelere ve açık toplam puana koşullu"
    else:status[n]="Posterior integrasyon denetimi geçmedi; puan bastırıldı"
 return pd.DataFrame({"Birey":ids,"Gözlenen madde":np.isfinite(x).sum(1),"Ağırlıklı toplam":totals,"Yetenek (θ)":theta,"SH (θ)":sd,"Yöntem":"EAPsum (açık kategori puanları)","Model":"NRM","Durum":status,"Belirsizlik türü":WARNING,"Kategori puanları":json.dumps(s.astype(int).tolist(),separators=(",",":"))})
