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
